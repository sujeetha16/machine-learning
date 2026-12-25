"""CPATV v0.1 controller, intervention policy enforcement, and structured audit logger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .dependency_model import EvidenceDependencyGraph
from .errors import InterventionError, ValidationError
from .identity import AgentRegistry
from .models import (
    AgentCapability,
    AuditEvent,
    InterventionAction,
    MessageEnvelope,
    VerifierProfile,
)
from .provenance import ProvenanceGraph
from .verification import PropagationAwareVerificationAllocator, VerificationPlan

SUPPORTED_INTERVENTIONS = frozenset(InterventionAction)


@dataclass(frozen=True)
class InterventionDecision:
    """Auditable CPATV control decision for one claim."""

    claim_id: str
    action: InterventionAction
    reason: str
    selected_verifier_ids: Tuple[str, ...]
    allocated_cost: float
    effective_independent_origins: int
    shared_origin_claims: Tuple[str, ...]
    contradictions_detected: int


class EventLogger:
    """Structured in-memory audit event log."""

    def __init__(self) -> None:
        self.events: List[AuditEvent] = []

    def log(self, event_type: str, actor_id: str, subject_id: str, **detail: object) -> AuditEvent:
        ev = AuditEvent(event_type=event_type, actor_id=actor_id, subject_id=subject_id, detail=dict(detail))
        self.events.append(ev)
        return ev


class CPATVController:
    """Orchestrates identity verification, provenance recording, verification allocation, and control."""

    def __init__(
        self,
        registry: AgentRegistry,
        graph: Optional[ProvenanceGraph] = None,
        allocator: Optional[PropagationAwareVerificationAllocator] = None,
        total_budget: float = 1.0,
        omega_eff: float = 0.65,
        dependency_graph: Optional[EvidenceDependencyGraph] = None,
    ) -> None:
        if total_budget < 0.0:
            raise ValidationError("total_budget must be non-negative.")
        self.registry = registry
        self.graph = graph or ProvenanceGraph()
        self.dependency_graph = dependency_graph
        self.allocator = allocator or PropagationAwareVerificationAllocator(())
        self.remaining_budget = float(total_budget)
        self.omega_eff = float(omega_eff)
        self.logger = EventLogger()
        self.decisions: Dict[str, InterventionDecision] = {}

    def process_message(self, envelope: MessageEnvelope) -> Tuple[InterventionDecision, ...]:
        """Verify message authenticity/replay, update provenance graph, and decide interventions."""
        self.registry.verify_and_record_message(envelope)
        self.logger.log("MESSAGE_VERIFIED", envelope.sender_id, envelope.message_id, seq=envelope.sequence_num)

        if envelope.evidence:
            self.registry.require_capability(envelope.sender_id, AgentCapability.ATTACH_EVIDENCE)
            for ev in envelope.evidence:
                self.graph.add_evidence(ev)
                self.logger.log("EVIDENCE_RECORDED", envelope.sender_id, ev.evidence_id, origin=ev.origin_id)

        if envelope.claims:
            self.registry.require_capability(envelope.sender_id, AgentCapability.SUBMIT_CLAIM)
            for cl in envelope.claims:
                self.graph.add_claim(cl)
                self.logger.log("CLAIM_RECORDED", envelope.sender_id, cl.claim_id, prior=cl.prior_belief)

        for edge in envelope.edges:
            self.graph.add_edge(edge)
            self.logger.log("EDGE_RECORDED", envelope.sender_id, f"{edge.source_node}->{edge.target_node}", edge_type=edge.edge_type.value)

        decisions: List[InterventionDecision] = []
        for cl in envelope.claims:
            plan: VerificationPlan = self.allocator.allocate(
                claim_id=cl.claim_id,
                graph=self.graph,
                available_budget=self.remaining_budget,
                omega_eff=self.omega_eff,
                dependency_graph=self.dependency_graph,
            )
            self.remaining_budget = max(0.0, self.remaining_budget - plan.total_cost)
            shared = tuple(sorted(self.graph.find_shared_origin_claims(cl.claim_id).keys()))
            contradictions = len(self.graph.detect_contradictions(cl.claim_id))
            dec = InterventionDecision(
                claim_id=cl.claim_id,
                action=plan.recommended_action,
                reason=plan.reason,
                selected_verifier_ids=tuple(v.verifier_id for v in plan.selected_verifiers),
                allocated_cost=plan.total_cost,
                effective_independent_origins=plan.effective_independent_origins,
                shared_origin_claims=shared,
                contradictions_detected=contradictions,
            )
            self.decisions[cl.claim_id] = dec
            decisions.append(dec)
            self.logger.log("INTERVENTION_DECIDED", "cpatv_controller", cl.claim_id, action=dec.action.value, reason=dec.reason)
        return tuple(decisions)

    def validate_manual_intervention(self, claim_id: str, action: InterventionAction | str) -> InterventionAction:
        """Validate explicit intervention requests against supported actions and registered claims."""
        if claim_id not in self.graph.claims:
            raise InterventionError(f"Cannot apply intervention to unknown claim '{claim_id}'.")
        try:
            act = action if isinstance(action, InterventionAction) else InterventionAction(str(action))
        except ValueError as exc:
            raise InterventionError(f"Unsupported intervention action '{action}'.") from exc
        if act not in SUPPORTED_INTERVENTIONS:
            raise InterventionError(f"Unsupported intervention action '{act}'.")
        return act
