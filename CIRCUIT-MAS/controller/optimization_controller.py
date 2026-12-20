"""Resource-constrained, dependence-aware controller (CIRCUIT-MAS adaptive optimizer)."""

from __future__ import annotations

from typing import Any

from controller.base import BaseController
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.types import AgentObservation, InterventionAction, InterventionDecision


class BudgetedOptimizationController(BaseController):
    """Adaptive controller selecting interventions by marginal risk-reduction per unit cost.

    Maintains a dynamic shadow price (Lagrange multiplier) that tightens as the
    remaining episode budget shrinks, preventing budget exhaustion early in an
    episode while prioritizing high-leverage, correlated-error pathways.
    """

    name = "circuit_mas_full"

    def __init__(
        self,
        risk_estimator: DependenceAwareRiskEstimator,
        graph_model: GraphRiskModel,
        intervention_costs: dict[str, float],
        max_budget: float,
        base_lambda: float = 0.20,
        use_dependence_blend: bool = True,
        use_budget_shadow_price: bool = True,
        verifier_detection_prob: float = 0.80,
    ) -> None:
        self.risk_estimator = risk_estimator
        self.graph_model = graph_model
        self.costs = {k: float(v) for k, v in intervention_costs.items()}
        self.max_budget = max(1e-6, float(max_budget))
        self.base_lambda = float(base_lambda)
        self.use_dependence_blend = use_dependence_blend
        self.use_budget_shadow_price = use_budget_shadow_price
        self.verifier_detection_prob = float(verifier_detection_prob)

    def _effective_lambda(self, available_budget: float) -> float:
        if not self.use_budget_shadow_price:
            return self.base_lambda
        frac = max(0.05, min(1.0, available_budget / self.max_budget))
        # Smoothly increase shadow price as budget depletes
        return self.base_lambda * (1.0 + 0.85 * (1.0 - frac))

    def _predict_delta(self, obs: AgentObservation) -> float:
        p_graph = self.graph_model.predict_downstream_risk_reduction(obs)
        if not self.use_dependence_blend:
            return p_graph
        p_dep = self.risk_estimator.predict_error_prob(obs)
        # Blend structural risk reduction with dependence-adjusted error probability
        exposure = 1.25 if obs.receiver_id == "executor" else min(1.25, 0.70 + 0.12 * obs.path_risk_degree)
        delta_dep = min(1.0, p_dep * exposure)
        return float(0.55 * p_graph + 0.45 * delta_dep)

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        delta = self._predict_delta(observation)
        lam = self._effective_lambda(available_budget)

        # Prefer verification or blocking on correlated/high-risk edges
        candidates = [
            (InterventionAction.ALLOW, 0.0),
            (InterventionAction.BLOCK, 0.90 * delta),
            (InterventionAction.VERIFY, self.verifier_detection_prob * delta),
            (InterventionAction.REROUTE, 0.65 * delta),
            (InterventionAction.ESCALATE, 0.98 * delta),
        ]

        best_action = InterventionAction.ALLOW
        best_utility = 0.0
        best_eff = 0.0
        best_cost = 0.0

        for action, eff_reduction in candidates:
            cost = self.costs.get(action.value, 0.0)
            if action != InterventionAction.ALLOW and cost > available_budget:
                continue
            utility = eff_reduction - lam * cost
            if utility > best_utility:
                best_utility = utility
                best_action = action
                best_eff = eff_reduction
                best_cost = cost

        return InterventionDecision(
            action=best_action,
            reason=f"opt_u={best_utility:.3f},lam={lam:.3f},delta={delta:.3f}",
            predicted_risk_reduction=best_eff,
            estimated_cost=best_cost,
            reroute_via="verifier" if best_action == InterventionAction.REROUTE else None,
        )
