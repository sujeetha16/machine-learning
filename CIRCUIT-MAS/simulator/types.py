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
    claim_propagated_error: dict[str, bool]
    claim_had_error_origin: dict[str, bool]
    total_intervention_cost: float
    num_interventions: int
    num_messages: int
    num_false_interventions: int  # intervened on a actually-correct message
    num_true_interventions: int  # intervened on an actually-incorrect message
    recovery_steps: list[int] = field(default_factory=list)
    step_logs: list[StepLog] = field(default_factory=list)

    @property
    def harmful_action_rate(self) -> float:
        if not self.claim_harmful:
            return 0.0
        return sum(self.claim_harmful.values()) / len(self.claim_harmful)

    @property
    def task_accuracy(self) -> float:
        if not self.claim_outcomes:
            return 0.0
        return sum(self.claim_outcomes.values()) / len(self.claim_outcomes)

    @property
    def error_propagation_rate(self) -> float:
        return sum(self.claim_propagated_error.values()) / max(1, self.num_claims)

    @property
    def incorrect_claims_reaching_executor(self) -> int:
        return sum(self.claim_incorrect_reached_executor.values())

    @property
    def false_intervention_rate(self) -> float:
        if self.num_interventions == 0:
            return 0.0
        return self.num_false_interventions / self.num_interventions

    @property
    def communication_overhead(self) -> float:
        return self.num_interventions / max(1, self.num_messages)
