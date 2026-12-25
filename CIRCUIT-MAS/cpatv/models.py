"""Core data models, message envelopes, claims, evidence, and interventions for CPATV v0.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, FrozenSet, Mapping, Optional, Tuple

from .errors import ValidationError


class AgentCapability(str, Enum):
    SUBMIT_CLAIM = "SUBMIT_CLAIM"
    ATTACH_EVIDENCE = "ATTACH_EVIDENCE"
    VERIFY_CLAIM = "VERIFY_CLAIM"
    EXECUTE_DECISION = "EXECUTE_DECISION"


class EdgeType(str, Enum):
    DERIVED_FROM = "DERIVED_FROM"
    INHERITED_FROM = "INHERITED_FROM"
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    VERIFIES = "VERIFIES"


class InterventionAction(str, Enum):
    ALLOW = "ALLOW"
    REQUEST_EVIDENCE = "REQUEST_EVIDENCE"
    VERIFY = "VERIFY"
    QUARANTINE = "QUARANTINE"
    REROUTE = "REROUTE"
    RESTRICT = "RESTRICT"
    BLOCK = "BLOCK"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class EvidenceRecord:
    """Structured evidence item with explicit origin tracking (never raw LLM self-report as truth)."""

    evidence_id: str
    origin_id: str
    content_summary: str
    reliability_prior: float
    is_independent_source: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.evidence_id.strip() or not self.origin_id.strip():
            raise ValidationError("evidence_id and origin_id must be non-empty.")
        if not (0.0 <= self.reliability_prior <= 1.0) or math.isnan(self.reliability_prior):
            raise ValidationError(f"reliability_prior must be in [0, 1], got {self.reliability_prior}")


@dataclass(frozen=True)
class ClaimRecord:
    """Explicitly structured atomic claim (placeholder extraction is not a hallucination detector)."""

    claim_id: str
    author_agent_id: str
    statement: str
    prior_belief: float
    downstream_impact: float = 1.0
    evidence_ids: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.claim_id.strip() or not self.author_agent_id.strip() or not self.statement.strip():
            raise ValidationError("claim_id, author_agent_id, and statement must be non-empty.")
        if not (0.0 <= self.prior_belief <= 1.0) or math.isnan(self.prior_belief):
            raise ValidationError(f"prior_belief must be in [0, 1], got {self.prior_belief}")
        if self.downstream_impact < 0.0 or math.isnan(self.downstream_impact):
            raise ValidationError(f"downstream_impact must be non-negative, got {self.downstream_impact}")


@dataclass(frozen=True)
class ProvenanceEdge:
    """Directed edge in the CPATV provenance and dependency graph."""

    source_node: str
    target_node: str
    edge_type: EdgeType
    origin_tag: Optional[str] = None


@dataclass(frozen=True)
class MessageEnvelope:
    """Authenticated, replay-protected agent message envelope."""

    message_id: str
    sender_id: str
    recipient_id: str
    sequence_num: int
    nonce: str
    claims: Tuple[ClaimRecord, ...] = ()
    evidence: Tuple[EvidenceRecord, ...] = ()
    edges: Tuple[ProvenanceEdge, ...] = ()
    hmac_signature: str = ""

    def canonical_payload(self) -> str:
        c_part = ";".join(
            f"{c.claim_id}:{c.author_agent_id}:{c.statement}:{c.prior_belief:.8f}:{c.downstream_impact:.8f}:{','.join(c.evidence_ids)}"
            for c in self.claims
        )
        e_part = ";".join(
            f"{e.evidence_id}:{e.origin_id}:{e.content_summary}:{e.reliability_prior:.8f}:{int(e.is_independent_source)}"
            for e in self.evidence
        )
        ed_part = ";".join(
            f"{ed.source_node}->{ed.target_node}:{ed.edge_type.value}:{ed.origin_tag or ''}"
            for ed in self.edges
        )
        return f"{self.message_id}|{self.sender_id}|{self.recipient_id}|{self.sequence_num}|{self.nonce}|{c_part}|{e_part}|{ed_part}"


@dataclass(frozen=True)
class VerifierProfile:
    """Registered verifier with explicit sensitivity, FPR, cost, and origin-dependence tag."""

    verifier_id: str
    origin_family: str
    sensitivity: float
    fpr: float
    cost: float
    evidence_ids: Tuple[str, ...] = ()
    provenance_known: bool = True

    def __post_init__(self) -> None:
        if not self.verifier_id.strip() or not self.origin_family.strip():
            raise ValidationError("verifier_id and origin_family must be non-empty.")
        if not (0.0 <= self.sensitivity <= 1.0) or not (0.0 <= self.fpr <= 1.0):
            raise ValidationError("sensitivity and fpr must be in [0, 1].")
        if self.cost < 0.0 or math.isnan(self.cost):
            raise ValidationError("cost must be non-negative.")


@dataclass(frozen=True)
class AuditEvent:
    """Structured audit log entry."""

    event_type: str
    actor_id: str
    subject_id: str
    detail: Mapping[str, Any]
