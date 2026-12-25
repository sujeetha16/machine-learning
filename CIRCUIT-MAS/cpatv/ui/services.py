"""Backend integration services connecting CPATV v0.1 + v0.2 to the interactive UI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cpatv import (
    AgentCapability,
    AgentRegistry,
    CPATVController,
    CPATVError,
    ClaimRecord,
    CorrelatedEvidenceAnalyzer,
    CorrelatedEvidenceReport,
    DependencyRelationType,
    EvidenceDependencyEdge,
    EvidenceDependencyGraph,
    EvidenceRecord,
    InterventionAction,
    InterventionDecision,
    MessageEnvelope,
    PropagationAwareVerificationAllocator,
    ProvenanceGraph,
    VerificationPlan,
    VerifierProfile,
)

from .state import CPATVWorkspaceState


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def create_default_verifiers() -> List[VerifierProfile]:
    """Return a deterministic set of candidate verifiers with varied provenance."""
    return [
        VerifierProfile("v_reuters_wire", "reuters_wire", 0.90, 0.05, 0.10),
        VerifierProfile("v_sec_edgar", "sec_edgar", 0.91, 0.04, 0.15),
        VerifierProfile("v_fda_registry", "fda_registry", 0.89, 0.05, 0.18),
        VerifierProfile("v_unknown_src", "unknown", 0.92, 0.04, 0.08, provenance_known=False),
    ]


def create_workspace(
    total_budget: float = 1.0,
    omega_eff: float = 0.65,
    verifiers: Optional[Sequence[VerifierProfile]] = None,
) -> CPATVWorkspaceState:
    """Create a fresh isolated CPATVWorkspaceState."""
    v_list = list(verifiers) if verifiers is not None else create_default_verifiers()
    registry = AgentRegistry()
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    allocator = PropagationAwareVerificationAllocator(verifiers=v_list)
    controller = CPATVController(
        registry=registry,
        graph=pg,
        allocator=allocator,
        total_budget=total_budget,
        omega_eff=omega_eff,
        dependency_graph=dg,
    )
    return CPATVWorkspaceState(
        registry=registry,
        provenance_graph=pg,
        dependency_graph=dg,
        verifiers=v_list,
        allocator=allocator,
        controller=controller,
        analyzer=CorrelatedEvidenceAnalyzer(),
        total_budget=float(total_budget),
        omega_eff=float(omega_eff),
    )


def _record_ui_event(
    state: CPATVWorkspaceState,
    event_type: str,
    actor_id: str,
    subject_id: str,
    detail: Dict[str, Any],
) -> None:
    state.ui_events.append(
        {
            "event_id": f"ui-{len(state.ui_events) + 1:04d}",
            "timestamp": _utc_now_iso(),
            "source": "ui_service",
            "event_type": event_type,
            "actor_id": actor_id,
            "subject_id": subject_id,
            "detail": detail,
        }
    )


def register_mock_agent(
    state: CPATVWorkspaceState,
    agent_id: str,
    provider: str,
    capabilities: Iterable[AgentCapability],
    shared_secret: str,
) -> None:
    try:
        ident = state.registry.register_agent(
            agent_id=agent_id,
            provider=provider,
            capabilities=frozenset(capabilities),
            shared_secret=shared_secret,
        )
        state.seq_counters.setdefault(agent_id, 0)
        _record_ui_event(
            state,
            "AGENT_REGISTERED",
            agent_id,
            agent_id,
            {"provider": ident.provider, "capabilities": sorted(c.value for c in ident.capabilities)},
        )
    except CPATVError as exc:
        _record_ui_event(state, "AGENT_REGISTRATION_REJECTED", agent_id or "<empty>", agent_id or "<empty>", {"error": str(exc)})
        raise


def register_evidence_item(
    state: CPATVWorkspaceState,
    evidence_id: str,
    origin_id: str,
    content_summary: str,
    reliability_prior: float,
    is_independent_source: bool = True,
    source_description: str = "",
) -> EvidenceRecord:
    try:
        metadata = {"source_description": source_description} if source_description.strip() else {}
        ev = EvidenceRecord(
            evidence_id=evidence_id,
            origin_id=origin_id,
            content_summary=content_summary,
            reliability_prior=reliability_prior,
            is_independent_source=is_independent_source,
            metadata=metadata,
        )
        state.provenance_graph.add_evidence(ev)
        state.dependency_graph.add_evidence(ev)
        _record_ui_event(
            state,
            "EVIDENCE_REGISTERED",
            "user_or_adapter",
            ev.evidence_id,
            {"origin_id": ev.origin_id, "prior": ev.reliability_prior},
        )
        return ev
    except CPATVError as exc:
        _record_ui_event(state, "EVIDENCE_REGISTRATION_REJECTED", "user_or_adapter", evidence_id or "<empty>", {"error": str(exc)})
        raise


def add_evidence_dependency(
    state: CPATVWorkspaceState,
    source_evidence_id: str,
    target_evidence_id: str,
    relation_type: DependencyRelationType,
    provenance_record: str,
    timestamp_or_event_id: Optional[str] = None,
    uncertainty_note: Optional[str] = None,
) -> EvidenceDependencyEdge:
    try:
        edge = EvidenceDependencyEdge(
            source_evidence_id=source_evidence_id,
            target_evidence_id=target_evidence_id,
            relation_type=relation_type,
            provenance_record=provenance_record,
            timestamp_or_event_id=timestamp_or_event_id or _utc_now_iso(),
            uncertainty_note=uncertainty_note,
        )
        state.dependency_graph.add_dependency(edge)
        _record_ui_event(
            state,
            "DEPENDENCY_ADDED",
            "user_or_adapter",
            f"{source_evidence_id}->{target_evidence_id}",
            {"relation_type": relation_type.value, "provenance_record": provenance_record},
        )
        return edge
    except CPATVError as exc:
        _record_ui_event(
            state,
            "DEPENDENCY_REJECTED",
            "user_or_adapter",
            f"{source_evidence_id}->{target_evidence_id}",
            {"error": str(exc)},
        )
        raise


def submit_claim_through_controller(
    state: CPATVWorkspaceState,
    claim_id: str,
    author_agent_id: str,
    statement: str,
    prior_belief: float,
    downstream_impact: float = 1.0,
    evidence_ids: Sequence[str] = (),
    recipient_id: str = "agent_exec",
) -> Tuple[InterventionDecision, CorrelatedEvidenceReport, VerificationPlan]:
    try:
        claim = ClaimRecord(
            claim_id=claim_id,
            author_agent_id=author_agent_id,
            statement=statement,
            prior_belief=prior_belief,
            downstream_impact=downstream_impact,
            evidence_ids=tuple(evidence_ids),
        )
        next_seq = max(
            state.seq_counters.get(author_agent_id, 0),
            state.registry._last_seq.get(author_agent_id, 0),
        ) + 1
        state.nonce_counter += 1
        envelope = state.registry.sign_envelope(
            MessageEnvelope(
                message_id=f"msg-{claim_id}-{next_seq}",
                sender_id=author_agent_id,
                recipient_id=recipient_id,
                sequence_num=next_seq,
                nonce=f"nonce-{state.nonce_counter:06d}",
                claims=(claim,),
            )
        )
        try:
            decisions = state.controller.process_message(envelope)
        finally:
            if author_agent_id in state.registry._last_seq:
                state.seq_counters[author_agent_id] = state.registry._last_seq[author_agent_id]
        decision = decisions[0]
        report = state.analyzer.analyze_claim(claim_id, state.provenance_graph, state.dependency_graph)
        plan = state.allocator.allocate(
            claim_id=claim_id,
            graph=state.provenance_graph,
            available_budget=state.controller.remaining_budget,
            omega_eff=state.omega_eff,
            dependency_graph=state.dependency_graph,
        )
        state.last_reports[claim_id] = report
        state.last_plans[claim_id] = plan
        return decision, report, plan
    except CPATVError as exc:
        _record_ui_event(
            state,
            "CLAIM_SUBMISSION_REJECTED",
            author_agent_id or "<unknown>",
            claim_id or "<empty>",
            {"error": str(exc)},
        )
        raise


def run_correlation_analysis(state: CPATVWorkspaceState, claim_id: str) -> CorrelatedEvidenceReport:
    report = state.analyzer.analyze_claim(claim_id, state.provenance_graph, state.dependency_graph)
    state.last_reports[claim_id] = report
    _record_ui_event(
        state,
        "CORRELATION_ANALYZED",
        "cpatv_analyzer",
        claim_id,
        {"classification": report.classification.value, "warnings": len(report.warnings)},
    )
    return report


def run_verification_allocation(
    state: CPATVWorkspaceState,
    claim_id: str,
    min_independent_verifiers: int = 1,
) -> VerificationPlan:
    plan = state.allocator.allocate(
        claim_id=claim_id,
        graph=state.provenance_graph,
        available_budget=state.controller.remaining_budget,
        min_independent_verifiers=min_independent_verifiers,
        omega_eff=state.omega_eff,
        dependency_graph=state.dependency_graph,
    )
    state.last_plans[claim_id] = plan
    _record_ui_event(
        state,
        "VERIFICATION_ALLOCATED",
        "cpatv_allocator",
        claim_id,
        {
            "action": plan.recommended_action.value,
            "selected": [v.verifier_id for v in plan.selected_verifiers],
            "cost": plan.total_cost,
        },
    )
    return plan


def apply_manual_intervention(
    state: CPATVWorkspaceState,
    claim_id: str,
    action: InterventionAction | str,
) -> InterventionAction:
    try:
        validated = state.controller.validate_manual_intervention(claim_id, action)
        _record_ui_event(
            state,
            "MANUAL_INTERVENTION_VALIDATED",
            "human_operator",
            claim_id,
            {"action": validated.value},
        )
        return validated
    except CPATVError as exc:
        _record_ui_event(
            state,
            "MANUAL_INTERVENTION_REJECTED",
            "human_operator",
            claim_id,
            {"error": str(exc)},
        )
        raise


def get_system_metrics(state: CPATVWorkspaceState) -> Dict[str, Any]:
    """Compute all dashboard metrics strictly from live backend state."""
    warning_count = sum(len(rep.warnings) for rep in state.last_reports.values())
    return {
        "agents_registered": len(state.registry._agents),
        "claims_processed": len(state.provenance_graph.claims),
        "evidence_records": len(state.provenance_graph.evidence),
        "dependency_edges": len(state.dependency_graph.edges),
        "provenance_warnings": warning_count,
        "verification_plans": len(state.last_plans),
        "controller_decisions": len(state.controller.decisions),
        "audit_events": len(state.controller.logger.events) + len(state.ui_events),
        "remaining_budget": state.controller.remaining_budget,
        "total_budget": state.total_budget,
        "data_origin": state.data_origin,
    }


def search_entities(state: CPATVWorkspaceState, query: str) -> List[Dict[str, str]]:
    """Search registered agents, claims, evidence, and verifiers by ID or text."""
    q = query.strip().lower()
    results: List[Dict[str, str]] = []
    for aid, ident in sorted(state.registry._agents.items()):
        if not q or q in aid.lower() or q in ident.provider.lower():
            results.append({"kind": "Agent", "id": aid, "summary": f"Provider: {ident.provider}"})
    for cid, cl in sorted(state.provenance_graph.claims.items()):
        if not q or q in cid.lower() or q in cl.statement.lower() or q in cl.author_agent_id.lower():
            results.append({"kind": "Claim", "id": cid, "summary": cl.statement[:72]})
    for eid, ev in sorted(state.provenance_graph.evidence.items()):
        if not q or q in eid.lower() or q in ev.origin_id.lower() or q in ev.content_summary.lower():
            results.append({"kind": "Evidence", "id": eid, "summary": f"Origin: {ev.origin_id}"})
    for v in sorted(state.verifiers, key=lambda x: x.verifier_id):
        if not q or q in v.verifier_id.lower() or q in v.origin_family.lower():
            results.append({"kind": "Verifier", "id": v.verifier_id, "summary": f"Origin: {v.origin_family}"})
    return results


def get_entity_kind(state: CPATVWorkspaceState, entity_id: Optional[str]) -> Optional[str]:
    """Return 'Agent', 'Claim', 'Evidence', or 'Verifier' for a known entity ID."""
    if not entity_id:
        return None
    if entity_id in state.registry._agents:
        return "Agent"
    if entity_id in state.provenance_graph.claims:
        return "Claim"
    if entity_id in state.provenance_graph.evidence:
        return "Evidence"
    if any(v.verifier_id == entity_id for v in state.verifiers):
        return "Verifier"
    return None


def trace_entity_lineage(state: CPATVWorkspaceState, entity_id: str) -> Dict[str, List[str]]:
    """Compute real upstream and downstream IDs for an evidence or claim entity."""
    upstream: List[str] = []
    downstream: List[str] = []
    if entity_id in state.dependency_graph.evidence:
        upstream.extend(sorted(state.dependency_graph.confirmed_ancestors(entity_id, include_self=False)))
        upstream.extend(sorted(state.dependency_graph.unknown_dependency_ancestors(entity_id)))
    if entity_id in state.provenance_graph.evidence or entity_id in state.provenance_graph.claims:
        upstream.extend(state.provenance_graph.trace_upstream(entity_id))
        downstream.extend(state.provenance_graph.trace_downstream(entity_id))
    return {
        "upstream": sorted(set(upstream)),
        "downstream": sorted(set(downstream)),
    }


def get_chronological_audit_log(state: CPATVWorkspaceState) -> List[Dict[str, Any]]:
    """Return combined controller and UI audit events."""
    rows: List[Dict[str, Any]] = []
    for idx, ev in enumerate(state.controller.logger.events, start=1):
        rows.append(
            {
                "event_id": f"ctrl-{idx:04d}",
                "source": "controller_logger",
                "event_type": ev.event_type,
                "actor_id": ev.actor_id,
                "subject_id": ev.subject_id,
                "detail": dict(ev.detail),
            }
        )
    for row in state.ui_events:
        rows.append(dict(row))
    return rows
