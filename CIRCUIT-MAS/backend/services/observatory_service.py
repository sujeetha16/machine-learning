"""Observatory backend services: Causal Propagation Lab, Counterfactual Workbench, and Command Parser."""

from __future__ import annotations

from typing import Any, Dict, List

from backend.schemas.api_models import CommandResponse
from cpatv import InterventionAction
from cpatv.ui import CPATVWorkspaceState, get_entity_kind, trace_entity_lineage


def build_causal_propagation_view(state: CPATVWorkspaceState, claim_id: str) -> Dict[str, Any]:
    """Assemble actual provenance, upstream/downstream lineage, and correlation data for a claim."""
    if claim_id not in state.provenance_graph.claims:
        raise ValueError(f"Unknown claim_id '{claim_id}'.")

    claim = state.provenance_graph.claims[claim_id]
    rep = state.analyzer.analyze_claim(
        claim_id, state.provenance_graph, state.dependency_graph
    )
    state.last_reports[claim_id] = rep
    lineage = trace_entity_lineage(state, claim_id)
    downstream_claims = [cid for cid in lineage["downstream"] if cid in state.provenance_graph.claims]
    derived_from_claims = [uid for uid in lineage["upstream"] if uid in state.provenance_graph.claims]

    supporting_evidence = []
    for eid in rep.direct_evidence_ids:
        ev = state.provenance_graph.evidence[eid]
        ev_lineage = trace_entity_lineage(state, eid)
        supporting_evidence.append(
            {
                "evidence_id": eid,
                "origin_id": ev.origin_id,
                "content_summary": ev.content_summary,
                "reliability_prior": ev.reliability_prior,
                "upstream_ancestors": ev_lineage["upstream"],
            }
        )

    return {
        "claim_id": claim.claim_id,
        "statement": claim.statement,
        "submitting_agent": claim.author_agent_id,
        "prior_belief": claim.prior_belief,
        "downstream_impact": claim.downstream_impact,
        "supporting_evidence": supporting_evidence,
        "derived_from_claims": derived_from_claims,
        "downstream_claims": downstream_claims,
        "origin_families": list(rep.origin_families),
        "all_ancestor_evidence_ids": list(rep.all_ancestor_evidence_ids),
        "shared_origin_claims": {k: list(v) for k, v in rep.shared_origin_claims.items()},
        "dependency_paths": [list(p) for p in rep.dependency_paths],
        "classification": rep.classification.value,
        "warnings": [
            {
                "warning_code": w.warning_code,
                "severity": w.severity,
                "message": w.message,
            }
            for w in rep.warnings
        ],
        "reasons": list(rep.reasons),
        "remaining_uncertainty": (
            "Graph connectivity and provenance separation do NOT prove causal influence or statistical independence."
        ),
    }


def build_counterfactual_strategies(state: CPATVWorkspaceState, claim_id: str) -> Dict[str, Any]:
    """Compare alternative intervention strategies using actual CPATV allocator & controller rules."""
    if claim_id not in state.provenance_graph.claims:
        raise ValueError(f"Unknown claim_id '{claim_id}'.")

    claim = state.provenance_graph.claims[claim_id]
    rep = state.analyzer.analyze_claim(
        claim_id, state.provenance_graph, state.dependency_graph
    )
    state.last_reports[claim_id] = rep
    budget = state.controller.remaining_budget
    risk = 1.0 - claim.prior_belief

    plan_1 = state.allocator.allocate(
        claim_id=claim_id,
        graph=state.provenance_graph,
        available_budget=budget,
        min_independent_verifiers=1,
        omega_eff=state.omega_eff,
        dependency_graph=state.dependency_graph,
    )
    plan_2 = state.allocator.allocate(
        claim_id=claim_id,
        graph=state.provenance_graph,
        available_budget=budget,
        min_independent_verifiers=2,
        omega_eff=state.omega_eff,
        dependency_graph=state.dependency_graph,
    )

    no_ver_action = InterventionAction.BLOCK.value if risk > state.omega_eff else InterventionAction.ALLOW.value

    strategies: List[Dict[str, Any]] = [
        {
            "strategy_id": "NO_VERIFICATION",
            "label": "No Additional Verification",
            "basis": "MODEL_DERIVED_ESTIMATE",
            "selected_verifiers": [],
            "verifier_provenance_status": "N/A",
            "verification_cost": 0.0,
            "projected_remaining_budget": round(budget, 4),
            "documented_dependency_overlap": rep.classification.value,
            "controller_action": no_ver_action,
            "expected_outcome": "Unavailable (no verification executed; relies solely on prior_belief vs omega_eff)",
            "unresolved_uncertainty": "Unverified prior risk remains.",
        },
        {
            "strategy_id": "SINGLE_DISTINCT_VERIFIER",
            "label": "1 Provenance-Distinct Verifier",
            "basis": "ACTUAL_ALLOCATOR_OUTPUT",
            "selected_verifiers": [v.verifier_id for v in plan_1.selected_verifiers],
            "verifier_provenance_status": (
                "PROVENANCE_DISTINCT" if plan_1.selected_verifiers else "INSUFFICIENT_INDEPENDENCE"
            ),
            "verification_cost": round(plan_1.total_cost, 4),
            "projected_remaining_budget": round(max(0.0, budget - plan_1.total_cost), 4),
            "documented_dependency_overlap": rep.classification.value,
            "controller_action": (
                "VERIFICATION_PLANNED"
                if plan_1.recommended_action == InterventionAction.VERIFY
                else plan_1.recommended_action.value
            ),
            "expected_outcome": "Scenario assumption: awaits external verifier execution (not executed in v0.7)",
            "unresolved_uncertainty": f"Reason: {plan_1.reason}; insufficient_independence={plan_1.insufficient_independence}",
        },
        {
            "strategy_id": "MULTI_DISTINCT_VERIFIERS",
            "label": "Multiple Distinct-Origin Verifiers (min=2)",
            "basis": "ACTUAL_ALLOCATOR_OUTPUT",
            "selected_verifiers": [v.verifier_id for v in plan_2.selected_verifiers],
            "verifier_provenance_status": (
                "PROVENANCE_DISTINCT" if len(plan_2.selected_verifiers) >= 2 else "PARTIAL_OR_INSUFFICIENT"
            ),
            "verification_cost": round(plan_2.total_cost, 4),
            "projected_remaining_budget": round(max(0.0, budget - plan_2.total_cost), 4),
            "documented_dependency_overlap": rep.classification.value,
            "controller_action": (
                "VERIFICATION_PLANNED"
                if plan_2.recommended_action == InterventionAction.VERIFY
                else plan_2.recommended_action.value
            ),
            "expected_outcome": "Scenario assumption: awaits external verifier execution (not executed in v0.7)",
            "unresolved_uncertainty": f"Selected {len(plan_2.selected_verifiers)} of 2 requested; reason: {plan_2.reason}",
        },
        {
            "strategy_id": "REQUEST_EVIDENCE",
            "label": "Request Additional Evidence",
            "basis": "HYPOTHETICAL_SCENARIO",
            "selected_verifiers": [],
            "verifier_provenance_status": "N/A",
            "verification_cost": 0.0,
            "projected_remaining_budget": round(budget, 4),
            "documented_dependency_overlap": rep.classification.value,
            "controller_action": InterventionAction.REQUEST_EVIDENCE.value,
            "expected_outcome": "Hypothetical: defers decision until new documented evidence is attached",
            "unresolved_uncertainty": "Claim remains unresolved until additional provenance is supplied.",
        },
        {
            "strategy_id": "ABSTAIN",
            "label": "Abstain Pending Further Evidence",
            "basis": "HYPOTHETICAL_SCENARIO",
            "selected_verifiers": [],
            "verifier_provenance_status": "N/A",
            "verification_cost": 0.0,
            "projected_remaining_budget": round(budget, 4),
            "documented_dependency_overlap": rep.classification.value,
            "controller_action": InterventionAction.ABSTAIN.value,
            "expected_outcome": "Hypothetical: avoids automated commitment under correlated or insufficient evidence",
            "unresolved_uncertainty": "Manual review or independent evidence required.",
        },
    ]

    actual_dec = state.controller.decisions.get(claim_id)
    return {
        "claim_id": claim_id,
        "observed_decision": actual_dec.action.value if actual_dec else "NONE",
        "remaining_budget": round(budget, 4),
        "strategies": strategies,
    }


def execute_observatory_command(state: CPATVWorkspaceState, raw_command: str) -> CommandResponse:
    """Parse and execute structured Observatory commands against live backend state."""
    cmd = " ".join(raw_command.strip().split())
    lower = cmd.lower()
    if not cmd:
        raise ValueError("Command cannot be empty.")

    if lower == "show shared evidence origins":
        matched = [
            cid
            for cid, rep in state.last_reports.items()
            if rep.classification.value == "CONFIRMED_SHARED_ORIGIN"
        ]
        return CommandResponse(
            ok=True,
            command_type="HIGHLIGHT_SHARED_ORIGINS",
            target_id=matched[0] if matched else None,
            target_workspace="OBSERVATORY",
            highlight_mode="Shared-Origin Highlight",
            matched_ids=matched,
            message=f"Highlighted {len(matched)} claim(s) with CONFIRMED_SHARED_ORIGIN.",
        )

    if lower == "show unknown provenance":
        matched = [
            eid
            for eid, ev in state.provenance_graph.evidence.items()
            if ev.origin_id.strip().lower() in {"", "unknown", "unspecified", "none", "n/a"}
            or not ev.is_independent_source
        ]
        return CommandResponse(
            ok=True,
            command_type="HIGHLIGHT_UNKNOWN_PROVENANCE",
            target_id=matched[0] if matched else None,
            target_workspace="OBSERVATORY",
            highlight_mode="Unknown-Provenance Highlight",
            matched_ids=matched,
            message=f"Highlighted {len(matched)} evidence record(s) with unknown/incomplete provenance.",
        )

    if lower.startswith("trace upstream "):
        target = cmd[len("trace upstream ") :].strip()
        if get_entity_kind(state, target) is None:
            raise ValueError(f"Unknown entity '{target}'.")
        lineage = trace_entity_lineage(state, target)
        return CommandResponse(
            ok=True,
            command_type="TRACE_UPSTREAM",
            target_id=target,
            target_workspace="OBSERVATORY",
            highlight_mode="Upstream Trace",
            matched_ids=lineage["upstream"],
            message=f"Upstream trace for '{target}': {len(lineage['upstream'])} node(s).",
        )

    if lower.startswith("trace downstream "):
        target = cmd[len("trace downstream ") :].strip()
        if get_entity_kind(state, target) is None:
            raise ValueError(f"Unknown entity '{target}'.")
        lineage = trace_entity_lineage(state, target)
        return CommandResponse(
            ok=True,
            command_type="TRACE_DOWNSTREAM",
            target_id=target,
            target_workspace="OBSERVATORY",
            highlight_mode="Downstream Trace",
            matched_ids=lineage["downstream"],
            message=f"Downstream trace for '{target}': {len(lineage['downstream'])} node(s).",
        )

    if lower.startswith("investigate "):
        target = cmd[len("investigate ") :].strip()
        if target not in state.provenance_graph.claims:
            raise ValueError(f"Unknown claim '{target}'.")
        return CommandResponse(
            ok=True,
            command_type="INVESTIGATE_CLAIM",
            target_id=target,
            target_workspace="CAUSAL_LAB",
            highlight_mode="Upstream Trace",
            matched_ids=[target],
            message=f"Opened Causal Propagation Lab for '{target}'.",
        )

    if lower.startswith("inspect verifier "):
        target = cmd[len("inspect verifier ") :].strip()
        if not any(v.verifier_id == target for v in state.verifiers):
            raise ValueError(f"Unknown verifier '{target}'.")
        return CommandResponse(
            ok=True,
            command_type="INSPECT_VERIFIER",
            target_id=target,
            target_workspace="OBSERVATORY",
            highlight_mode="None",
            matched_ids=[target],
            message=f"Selected verifier '{target}' in Contextual Inspector.",
        )

    if lower.startswith("find "):
        target = cmd[len("find ") :].strip()
        if get_entity_kind(state, target) is None:
            raise ValueError(f"Entity '{target}' not found in workspace.")
        return CommandResponse(
            ok=True,
            command_type="FIND_ENTITY",
            target_id=target,
            target_workspace="OBSERVATORY",
            highlight_mode="None",
            matched_ids=[target],
            message=f"Located '{target}' ({get_entity_kind(state, target)}).",
        )

    raise ValueError(
        "Unrecognized command. Supported: 'Find <id>', 'Investigate <claim_id>', "
        "'Trace upstream <id>', 'Trace downstream <id>', 'Show shared evidence origins', "
        "'Show unknown provenance', 'Inspect verifier <verifier_id>'."
    )
