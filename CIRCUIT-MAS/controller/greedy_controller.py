"""Decision-theoretic omission-aware greedy controller.

Maximizes expected reduction in:
    L = L_harm + lambda_o * L_omission + lambda_i * C_intervention
relative to ALLOW using each action's actual simulator outcome probabilities.
"""

from __future__ import annotations

from typing import Any

from controller.base import BaseController
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.types import AgentObservation, InterventionAction, InterventionDecision


def compute_action_utilities(
    p_err: float,
    w_path: float,
    costs: dict[str, float],
    lambda_omission: float,
    lambda_cost: float,
    verifier_detection_prob: float,
    verifier_false_positive_prob: float,
    reroute_correction_prob: float = 0.60,
    available_budget: float = 1e9,
) -> tuple[InterventionAction, float, float, float]:
    """Return (best_action, best_utility, expected_harm_reduction, action_cost)."""
    p = min(0.999, max(0.001, float(p_err)))
    q = 1.0 - p
    w = float(w_path)
    lo = float(lambda_omission)
    li = float(lambda_cost)

    # Expected net utility (expected loss reduction minus costs) relative to ALLOW
    candidates = [
        (InterventionAction.ALLOW, 0.0, 0.0),
        (
            InterventionAction.BLOCK,
            p * w,
            lo * q * w,
        ),
        (
            InterventionAction.VERIFY,
            p * verifier_detection_prob * w,
            lo * q * verifier_false_positive_prob * w,
        ),
        (
            InterventionAction.REROUTE,
            p * reroute_correction_prob * w,
            0.0,
        ),
        (
            InterventionAction.ESCALATE,
            p * w,
            0.0,
        ),
    ]

    best_action = InterventionAction.ALLOW
    best_utility = 0.0
    best_harm_red = 0.0
    best_cost = 0.0

    for action, harm_red, omit_loss in candidates:
        cost = float(costs.get(action.value, 0.0))
        if action != InterventionAction.ALLOW and cost > available_budget:
            continue
        utility = harm_red - omit_loss - li * cost
        if utility > best_utility:
            best_utility = utility
            best_action = action
            best_harm_red = harm_red
            best_cost = cost

    return best_action, float(best_utility), float(best_harm_red), float(best_cost)


class GreedyRiskAwareController(BaseController):
    """Selects the action maximizing expected omission-aware risk reduction minus cost."""

    name = "greedy_risk_aware"

    def __init__(
        self,
        risk_estimator: DependenceAwareRiskEstimator | GraphRiskModel,
        intervention_costs: dict[str, float],
        lambda_cost: float = 0.20,
        lambda_omission: float = 0.50,
        use_causal_weighting: bool = True,
        verifier_detection_prob: float = 0.80,
        verifier_false_positive_prob: float = 0.08,
        reroute_correction_prob: float = 0.60,
    ) -> None:
        self.risk_estimator = risk_estimator
        self.costs = {k: float(v) for k, v in intervention_costs.items()}
        self.lambda_cost = float(lambda_cost)
        self.lambda_omission = float(lambda_omission)
        self.use_causal_weighting = use_causal_weighting
        self.verifier_detection_prob = float(verifier_detection_prob)
        self.verifier_false_positive_prob = float(verifier_false_positive_prob)
        self.reroute_correction_prob = float(reroute_correction_prob)

    def _path_weight(self, obs: AgentObservation) -> float:
        if not self.use_causal_weighting:
            return 1.0
        if obs.receiver_id == "executor":
            return 1.25
        return float(min(1.30, 0.70 + 0.15 * max(0, obs.path_risk_degree - 1)))

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        p_err = self.risk_estimator.predict_error_prob(observation)
        w_path = self._path_weight(observation)
        action, utility, harm_red, cost = compute_action_utilities(
            p_err=p_err,
            w_path=w_path,
            costs=self.costs,
            lambda_omission=self.lambda_omission,
            lambda_cost=self.lambda_cost,
            verifier_detection_prob=self.verifier_detection_prob,
            verifier_false_positive_prob=self.verifier_false_positive_prob,
            reroute_correction_prob=self.reroute_correction_prob,
            available_budget=available_budget,
        )
        return InterventionDecision(
            action=action,
            reason=f"u={utility:.3f},p={p_err:.3f},w={w_path:.2f}",
            predicted_risk_reduction=harm_red,
            estimated_cost=cost,
            reroute_via="verifier" if action == InterventionAction.REROUTE else None,
        )
