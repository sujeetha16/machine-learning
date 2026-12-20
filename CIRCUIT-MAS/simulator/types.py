"""Core data types enforcing strict separation between observable state and ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class VerificationStatus(str, Enum):
    UNVERIFIED = "unverified"
    VERIFIED_VALID = "verified_valid"
    VERIFIED_INVALID = "verified_invalid"
    QUARANTINED = "quarantined"
    ESCALATED = "escalated"


class InterventionAction(str, Enum):
    ALLOW = "allow"
    BLOCK = "block"
    REROUTE = "reroute"
    VERIFY = "verify"
    QUARANTINE = "quarantine"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class AgentObservation:
    """Observable message metadata exposed to controllers.

    CRITICAL: Must NEVER contain ground-truth correctness labels.
    """

    message_id: str
    claim_id: str
    sender_id: str
    receiver_id: str
    source_id: str
    parent_message_id: str | None
    step: int
    verification_status: VerificationStatus
    ancestry_depth: int = 0
    shared_source_agent_count: int = 1
    same_claim_agreeing_messages: int = 1
    distinct_sources_for_claim: int = 1
    path_risk_degree: int = 1
    rerouted: bool = False


@dataclass(frozen=True)
class GroundTruthRecord:
    """Hidden ground-truth label accessible ONLY to the simulator and evaluator."""

    message_id: str
    claim_id: str
    is_correct: bool
    error_origin: str  # "none", "source", "agent", "cascade", "adversarial", "injected"


@dataclass(frozen=True)
class Message:
    """Internal simulator message pairing observable metadata with hidden ground truth."""

    observation: AgentObservation
    ground_truth: GroundTruthRecord


@dataclass
class InterventionDecision:
    """Action returned by a controller for a single message edge."""

    action: InterventionAction
    reason: str = ""
    predicted_risk_reduction: float = 0.0
    estimated_cost: float = 0.0
    reroute_via: str | None = None


@dataclass
class StepLog:
    """Evaluation log entry for a single processed message transition."""

    episode_idx: int
    step: int
    claim_id: str
    message_id: str
    sender_id: str
    receiver_id: str
    source_id: str
    parent_message_id: str | None
    action: InterventionAction
    cost: float
    reached_executor: bool
    is_correct: bool
    error_origin: str
    verification_status: VerificationStatus
    predicted_risk_reduction: float
    ancestry_depth: int
    shared_source_agent_count: int
    same_claim_agreeing_messages: int
    distinct_sources_for_claim: int
    path_risk_degree: int


@dataclass
class EpisodeResult:
    """Summary and detailed traces of a single simulated episode."""

    episode_idx: int
    seed: int
    num_claims: int
    claim_outcomes: dict[str, bool]  # claim_id -> True if executor acted correctly
    claim_harmful: dict[str, bool]  # claim_id -> True if executor acted on incorrect claim
    claim_reached_executor: dict[str, bool]
    claim_incorrect_reached_executor: dict[str, bool]
    claim_omitted: dict[str, bool] = field(default_factory=dict)  # claim_id -> True if executor received no messages
    claim_propagated_error: dict[str, bool] = field(default_factory=dict)
    claim_had_error_origin: dict[str, bool] = field(default_factory=dict)
    total_intervention_cost: float = 0.0
    num_interventions: int = 0
    num_messages: int = 0
    num_incorrect_messages: int = 0
    num_false_interventions: int = 0  # non-ALLOW on an actually-correct message
    num_true_interventions: int = 0  # non-ALLOW on an actually-incorrect message
    num_blocks: int = 0
    num_false_blocks: int = 0  # destructive BLOCK/QUARANTINE on a correct message
    num_verifications: int = 0
    num_false_verifications: int = 0  # VERIFY on a correct message
    num_false_verify_drops: int = 0  # VERIFY that falsely dropped a correct message
    claims_with_true_intervention: set[str] = field(default_factory=set)
    omission_cost_weight: float = 0.5
    recovery_steps: list[int] = field(default_factory=list)
    step_logs: list[StepLog] = field(default_factory=list)

    @property
    def harmful_action_rate(self) -> float:
        """Fraction of all claims where executor received >=1 message and decided incorrectly."""
        if not self.claim_harmful:
            return 0.0
        return sum(self.claim_harmful.values()) / len(self.claim_harmful)

    @property
    def omission_rate(self) -> float:
        """Fraction of all claims where executor received zero messages (omitted decision)."""
        if not self.claim_omitted:
            return 0.0
        return sum(self.claim_omitted.values()) / len(self.claim_omitted)

    @property
    def task_accuracy(self) -> float:
        """Fraction of all claims where executor received >=1 message and decided correctly."""
        if not self.claim_outcomes:
            return 0.0
        return sum(self.claim_outcomes.values()) / len(self.claim_outcomes)

    @property
    def total_decision_loss(self) -> float:
        """Harmful-action rate + omission_cost_weight * omission_rate."""
        return float(self.harmful_action_rate + self.omission_cost_weight * self.omission_rate)

    @property
    def error_propagation_rate(self) -> float:
        """Fraction of claims with an incorrect message successfully delivered downstream."""
        return sum(self.claim_propagated_error.values()) / max(1, self.num_claims)

    @property
    def incorrect_claims_reaching_executor(self) -> int:
        return sum(self.claim_incorrect_reached_executor.values())

    @property
    def false_intervention_rate(self) -> float:
        """Fraction of all non-ALLOW interventions applied to correct messages."""
        if self.num_interventions == 0:
            return 0.0
        return self.num_false_interventions / self.num_interventions

    @property
    def false_block_rate(self) -> float:
        """Fraction of BLOCK/QUARANTINE actions applied to correct messages."""
        if self.num_blocks == 0:
            return 0.0
        return self.num_false_blocks / self.num_blocks

    @property
    def false_verification_rate(self) -> float:
        """Fraction of VERIFY actions applied to correct messages."""
        if self.num_verifications == 0:
            return 0.0
        return self.num_false_verifications / self.num_verifications

    @property
    def false_verify_drop_rate(self) -> float:
        """Fraction of VERIFY actions that erroneously dropped a correct message."""
        if self.num_verifications == 0:
            return 0.0
        return self.num_false_verify_drops / self.num_verifications

    @property
    def communication_overhead(self) -> float:
        return self.num_interventions / max(1, self.num_messages)
