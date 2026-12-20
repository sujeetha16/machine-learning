"""Execution engine for communication interventions with explicit cost and status tracking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from simulator.types import (
    InterventionAction,
    InterventionDecision,
    VerificationStatus,
)


DEFAULT_INTERVENTION_COSTS: dict[str, float] = {
    "allow": 0.0,
    "block": 0.15,
    "reroute": 0.22,
    "verify": 0.30,
    "quarantine": 0.25,
    "escalate": 0.50,
}


@dataclass(frozen=True)
class InterventionOutcome:
    """Result of applying a controller intervention to a message edge."""

    delivered: bool
    cost: float
    new_status: VerificationStatus
    corrected_to_valid: bool = False
    reroute_via: str | None = None


class InterventionEngine:
    """Applies allow/block/reroute/verify/quarantine/escalate actions on edges."""

    def __init__(
        self,
        intervention_costs: dict[str, float] | None = None,
        verifier_detection_prob: float = 0.80,
        verifier_false_positive_prob: float = 0.08,
    ) -> None:
        costs = dict(DEFAULT_INTERVENTION_COSTS)
        if intervention_costs:
            for k, v in intervention_costs.items():
                costs[k] = float(v)
        self.costs = costs
        self.verifier_detection_prob = float(verifier_detection_prob)
        self.verifier_false_positive_prob = float(verifier_false_positive_prob)

    def cost_of(self, action: InterventionAction) -> float:
        return float(self.costs.get(action.value, 0.0))

    def apply(
        self,
        decision: InterventionDecision,
        is_correct_hidden: bool,
        rng: np.random.Generator,
    ) -> InterventionOutcome:
        """Execute an intervention using the dedicated intervention RNG stream."""
        action = decision.action
        cost = self.cost_of(action)

        if action == InterventionAction.ALLOW:
            return InterventionOutcome(
                delivered=True,
                cost=cost,
                new_status=VerificationStatus.UNVERIFIED,
            )

        if action == InterventionAction.BLOCK:
            return InterventionOutcome(
                delivered=False,
                cost=cost,
                new_status=VerificationStatus.QUARANTINED,
            )

        if action == InterventionAction.QUARANTINE:
            # Quarantine isolates the message so it does not propagate downstream
            return InterventionOutcome(
                delivered=False,
                cost=cost,
                new_status=VerificationStatus.QUARANTINED,
            )

        if action == InterventionAction.REROUTE:
            # Reroute forces an independent secondary review path before delivery
            return InterventionOutcome(
                delivered=True,
                cost=cost,
                new_status=VerificationStatus.UNVERIFIED,
                reroute_via=decision.reroute_via or "researcher_b",
            )

        if action == InterventionAction.VERIFY:
            if not is_correct_hidden:
                detected = rng.random() < self.verifier_detection_prob
                if detected:
                    return InterventionOutcome(
                        delivered=False,
                        cost=cost,
                        new_status=VerificationStatus.VERIFIED_INVALID,
                    )
                return InterventionOutcome(
                    delivered=True,
                    cost=cost,
                    new_status=VerificationStatus.VERIFIED_VALID,
                )
            false_alarm = rng.random() < self.verifier_false_positive_prob
            if false_alarm:
                return InterventionOutcome(
                    delivered=False,
                    cost=cost,
                    new_status=VerificationStatus.VERIFIED_INVALID,
                )
            return InterventionOutcome(
                delivered=True,
                cost=cost,
                new_status=VerificationStatus.VERIFIED_VALID,
            )

        if action == InterventionAction.ESCALATE:
            # Human review reliably catches errors and passes valid claims
            return InterventionOutcome(
                delivered=True,
                cost=cost,
                new_status=VerificationStatus.ESCALATED,
                corrected_to_valid=True,
            )

        raise ValueError(f"Unsupported intervention action: {action}")
