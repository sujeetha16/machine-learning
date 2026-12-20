"""Greedy causal risk-aware controller: e* = argmax [Delta_hat(e) - lambda * Cost(e)]."""

from __future__ import annotations

from typing import Any

from controller.base import BaseController
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.types import AgentObservation, InterventionAction, InterventionDecision


class GreedyRiskAwareController(BaseController):
    """Selects the intervention maximizing predicted risk reduction minus lambda * cost."""

    name = "greedy_risk_aware"

    def __init__(
        self,
        risk_estimator: DependenceAwareRiskEstimator | GraphRiskModel,
        intervention_costs: dict[str, float],
        lambda_cost: float = 0.20,
        use_causal_weighting: bool = True,
        verifier_detection_prob: float = 0.80,
    ) -> None:
        self.risk_estimator = risk_estimator
        self.costs = {k: float(v) for k, v in intervention_costs.items()}
        self.lambda_cost = float(lambda_cost)
        self.use_causal_weighting = use_causal_weighting
        self.verifier_detection_prob = float(verifier_detection_prob)

    def _estimate_delta(self, obs: AgentObservation) -> float:
        if isinstance(self.risk_estimator, GraphRiskModel) and self.use_causal_weighting:
            return self.risk_estimator.predict_downstream_risk_reduction(obs)
        p_err = self.risk_estimator.predict_error_prob(obs)
        if not self.use_causal_weighting:
            return p_err
        exposure = min(1.30, 0.70 + 0.15 * max(0, obs.path_risk_degree - 1))
        if obs.receiver_id == "executor":
            exposure = 1.25
        return float(min(1.0, p_err * exposure))

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        delta = self._estimate_delta(observation)

        # Candidate actions and expected effective risk reduction fraction
        candidates = [
            (InterventionAction.ALLOW, 0.0),
            (InterventionAction.BLOCK, 0.90 * delta),
            (InterventionAction.VERIFY, self.verifier_detection_prob * delta),
            (InterventionAction.REROUTE, 0.65 * delta),
            (InterventionAction.ESCALATE, 0.98 * delta),
        ]

        best_action = InterventionAction.ALLOW
        best_score = 0.0
        best_delta = 0.0
        best_cost = 0.0

        for action, eff_reduction in candidates:
            cost = self.costs.get(action.value, 0.0)
            if cost > available_budget and action != InterventionAction.ALLOW:
                continue
            score = eff_reduction - self.lambda_cost * cost
            if score > best_score:
                best_score = score
                best_action = action
                best_delta = eff_reduction
                best_cost = cost

        return InterventionDecision(
            action=best_action,
            reason=f"utility={best_score:.3f},delta={delta:.3f}",
            predicted_risk_reduction=best_delta,
            estimated_cost=best_cost,
            reroute_via="verifier" if best_action == InterventionAction.REROUTE else None,
        )
