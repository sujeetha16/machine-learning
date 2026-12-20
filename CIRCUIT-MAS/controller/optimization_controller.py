"""Resource-constrained, omission-aware, dependence-aware controller (CIRCUIT-MAS)."""

from __future__ import annotations

from typing import Any

from controller.base import BaseController
from controller.greedy_controller import compute_action_utilities
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.types import AgentObservation, InterventionAction, InterventionDecision


class BudgetedOptimizationController(BaseController):
    """Adaptive controller blending graph + dependence risk with omission-aware utility
    and a dynamic budget shadow price (Lagrange multiplier).
    """

    name = "circuit_mas_full"

    def __init__(
        self,
        risk_estimator: DependenceAwareRiskEstimator,
        graph_model: GraphRiskModel,
        intervention_costs: dict[str, float],
        max_budget: float,
        base_lambda: float = 0.20,
        lambda_omission: float = 0.50,
        use_dependence_blend: bool = True,
        use_budget_shadow_price: bool = True,
        verifier_detection_prob: float = 0.80,
        verifier_false_positive_prob: float = 0.08,
        reroute_correction_prob: float = 0.60,
    ) -> None:
        self.risk_estimator = risk_estimator
        self.graph_model = graph_model
        self.costs = {k: float(v) for k, v in intervention_costs.items()}
        self.max_budget = max(1e-6, float(max_budget))
        self.base_lambda = float(base_lambda)
        self.lambda_omission = float(lambda_omission)
        self.use_dependence_blend = use_dependence_blend
        self.use_budget_shadow_price = use_budget_shadow_price
        self.verifier_detection_prob = float(verifier_detection_prob)
        self.verifier_false_positive_prob = float(verifier_false_positive_prob)
        self.reroute_correction_prob = float(reroute_correction_prob)

    def _effective_lambda(self, available_budget: float) -> float:
        if not self.use_budget_shadow_price:
            return self.base_lambda
        frac = max(0.05, min(1.0, available_budget / self.max_budget))
        return self.base_lambda * (1.0 + 0.85 * (1.0 - frac))

    def _predict_error_prob(self, obs: AgentObservation) -> float:
        p_graph = self.graph_model.predict_error_prob(obs)
        if not self.use_dependence_blend:
            return p_graph
        p_dep = self.risk_estimator.predict_error_prob(obs)
        return float(0.65 * p_graph + 0.35 * p_dep)

    def _path_weight(self, obs: AgentObservation) -> float:
        if not self.graph_model.use_graph_features:
            return 1.0
        if obs.receiver_id == "executor":
            return 1.25
        return float(min(1.30, 0.70 + 0.12 * obs.path_risk_degree))

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        p_err = self._predict_error_prob(observation)
        w_path = self._path_weight(observation)
        lam = self._effective_lambda(available_budget)
        action, utility, harm_red, cost = compute_action_utilities(
            p_err=p_err,
            w_path=w_path,
            costs=self.costs,
            lambda_omission=self.lambda_omission,
            lambda_cost=lam,
            verifier_detection_prob=self.verifier_detection_prob,
            verifier_false_positive_prob=self.verifier_false_positive_prob,
            reroute_correction_prob=self.reroute_correction_prob,
            available_budget=available_budget,
        )
        return InterventionDecision(
            action=action,
            reason=f"opt_u={utility:.3f},lam={lam:.3f},p={p_err:.3f},w={w_path:.2f}",
            predicted_risk_reduction=harm_red,
            estimated_cost=cost,
            reroute_via="verifier" if action == InterventionAction.REROUTE else None,
        )
