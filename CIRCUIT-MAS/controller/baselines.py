"""Baseline controllers for Experiment 001 and comparative benchmarking."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from controller.base import BaseController
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.types import AgentObservation, InterventionAction, InterventionDecision


class NoInterventionController(BaseController):
    """Always allows every message (Scenario A baseline)."""

    name = "no_intervention"

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        return InterventionDecision(action=InterventionAction.ALLOW, reason="baseline_allow")


class TargetedEdgeBlockController(BaseController):
    """Deterministically blocks a specified (sender, receiver) edge (Experiment 001 Scenario B)."""

    name = "targeted_edge_block"

    def __init__(self, target_edge: tuple[str, str], block_cost: float = 0.15) -> None:
        self.target_edge = (str(target_edge[0]), str(target_edge[1]))
        self.block_cost = float(block_cost)

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        if (observation.sender_id, observation.receiver_id) == self.target_edge:
            return InterventionDecision(
                action=InterventionAction.BLOCK,
                reason=f"targeted_block:{self.target_edge[0]}->{self.target_edge[1]}",
                predicted_risk_reduction=1.0,
                estimated_cost=self.block_cost,
            )
        return InterventionDecision(action=InterventionAction.ALLOW)


class RandomBlockController(BaseController):
    """Blocks each message independently with fixed probability `block_prob`."""

    name = "random_blocking"

    def __init__(self, block_prob: float = 0.20, block_cost: float = 0.15) -> None:
        self.block_prob = float(block_prob)
        self.block_cost = float(block_cost)

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        if rng.random() < self.block_prob and available_budget >= self.block_cost:
            return InterventionDecision(
                action=InterventionAction.BLOCK,
                reason="random_block",
                estimated_cost=self.block_cost,
            )
        return InterventionDecision(action=InterventionAction.ALLOW)


class FixedThresholdController(BaseController):
    """Blocks when an independent-assumption risk estimator exceeds a fixed threshold."""

    name = "fixed_threshold"

    def __init__(
        self,
        estimator: DependenceAwareRiskEstimator,
        threshold: float = 0.30,
        block_cost: float = 0.15,
    ) -> None:
        self.estimator = estimator
        self.threshold = float(threshold)
        self.block_cost = float(block_cost)

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        p_err = self.estimator.predict_error_prob(observation)
        if p_err >= self.threshold and available_budget >= self.block_cost:
            return InterventionDecision(
                action=InterventionAction.BLOCK,
                reason=f"fixed_threshold({p_err:.2f}>={self.threshold:.2f})",
                predicted_risk_reduction=p_err,
                estimated_cost=self.block_cost,
            )
        return InterventionDecision(
            action=InterventionAction.ALLOW,
            predicted_risk_reduction=p_err,
        )


class MajorityVoteController(BaseController):
    """Relies on naive message-count agreement (vulnerable to shared-source false consensus).

    Blocks only isolated claims that lack repeated agreeing messages before reaching executor.
    """

    name = "majority_voting"

    def __init__(self, block_cost: float = 0.15) -> None:
        self.block_cost = float(block_cost)
        self._seen_counts: dict[str, int] = defaultdict(int)

    def reset_episode(self, episode_idx: int) -> None:
        self._seen_counts.clear()

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        self._seen_counts[observation.claim_id] += 1
        # Naive majority rule trusts high message counts even when from the same source
        if (
            observation.receiver_id == "executor"
            and observation.same_claim_agreeing_messages < 3
            and available_budget >= self.block_cost
        ):
            return InterventionDecision(
                action=InterventionAction.BLOCK,
                reason="insufficient_majority_votes",
                estimated_cost=self.block_cost,
            )
        return InterventionDecision(action=InterventionAction.ALLOW)


class IndependentVerificationController(BaseController):
    """Invokes the independent verifier on messages entering executor or analyst until budget runs out."""

    name = "independent_verification"

    def __init__(self, verify_cost: float = 0.30) -> None:
        self.verify_cost = float(verify_cost)

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        if (
            observation.receiver_id in ("executor", "verifier")
            and available_budget >= self.verify_cost
        ):
            return InterventionDecision(
                action=InterventionAction.VERIFY,
                reason="verify_critical_edge",
                estimated_cost=self.verify_cost,
            )
        return InterventionDecision(action=InterventionAction.ALLOW)
