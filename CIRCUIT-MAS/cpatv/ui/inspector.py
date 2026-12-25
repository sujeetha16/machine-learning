"""Contextual Intelligence Inspector for Agent, Claim, Evidence, and Verifier entities."""

from __future__ import annotations

import streamlit as st

from cpatv import InterventionAction

from .components import render_classification_badge
from .services import get_entity_kind, trace_entity_lineage
from .state import CPATVWorkspaceState


def render_contextual_inspector(state: CPATVWorkspaceState, entity_id: str | None) -> None:
    """Render clean, structured inspection details for the currently selected entity."""
    st.markdown("<div class='cm-panel-title'>Contextual Inspector</div>", unsafe_allow_html=True)
    kind = get_entity_kind(state, entity_id)
    if not entity_id or kind is None:
        st.caption("Select any Agent, Claim, Evidence, or Verifier from the canvas or search bar.")
        return

    st.markdown(f"**Entity:** `{entity_id}` &nbsp;|&nbsp; **Type:** `{kind}`")

    if kind == "Agent":
        ident = state.registry.get_agent(entity_id)
        caps = ", ".join(sorted(c.value for c in ident.capabilities)) or "None"
        subs = [cl.claim_id for cl in state.provenance_graph.claims.values() if cl.author_agent_id == entity_id]
        st.markdown(
            f"- **Provider:** `{ident.provider}`\n"
            f"- **Registration:** `Registered` (`{'Active' if ident.active else 'Disabled'}`)\n"
            f"- **Auth Info:** `HMAC-SHA256` (last seq `{state.registry._last_seq.get(entity_id, 0)}`)\n"
            f"- **Capabilities:** `{caps}`\n"
            f"- **Submissions:** `{', '.join(subs) if subs else 'None'}`"
        )
        st.caption("Note: HMAC authentication proves local message integrity, not reasoning correctness.")

    elif kind == "Claim":
        cl = state.provenance_graph.claims[entity_id]
        rep = state.last_reports.get(entity_id)
        plan = state.last_plans.get(entity_id)
        dec = state.controller.decisions.get(entity_id)

        st.markdown(f"**Statement:** {cl.statement}")
        st.markdown(
            f"- **Submitting Agent:** `{cl.author_agent_id}`\n"
            f"- **Prior / Impact:** `{cl.prior_belief:.2f}` / `{cl.downstream_impact:.1f}`\n"
            f"- **Evidence Refs:** `{', '.join(cl.evidence_ids) if cl.evidence_ids else 'None'}`"
        )
        if rep:
            st.markdown(render_classification_badge(rep.classification.value), unsafe_allow_html=True)
            if rep.warnings:
                for w in rep.warnings:
                    st.warning(f"{w.warning_code}: {w.message}")
        if plan:
            sel_v = ", ".join(v.verifier_id for v in plan.selected_verifiers) or "None"
            p_status = "VERIFICATION PLANNED" if plan.recommended_action == InterventionAction.VERIFY else plan.recommended_action.value
            st.markdown(f"- **Verification Plan:** `{p_status}` (verifiers: `{sel_v}`, cost: `{plan.total_cost:.2f}`)")
        if dec:
            st.markdown(f"- **Controller Decision:** `{dec.action.value}` (`{dec.reason}`)")
        st.caption("Remaining uncertainty: Provenance status does not prove claim truth or statistical independence.")

    elif kind == "Evidence":
        ev = state.provenance_graph.evidence[entity_id]
        lineage = trace_entity_lineage(state, entity_id)
        st.markdown(
            f"- **Origin ID:** `{ev.origin_id}`\n"
            f"- **Reliability Prior:** `{ev.reliability_prior:.2f}`\n"
            f"- **Summary:** {ev.content_summary}\n"
            f"- **Ancestors:** `{', '.join(lineage['upstream']) if lineage['upstream'] else 'None'}`\n"
            f"- **Descendants:** `{', '.join(lineage['downstream']) if lineage['downstream'] else 'None'}`"
        )
        if entity_id in state.dependency_graph.evidence:
            paths = state.dependency_graph.trace_dependency_paths(entity_id)
            if paths:
                st.code("\n".join(" <- ".join(p) for p in paths), language="text")

    elif kind == "Verifier":
        v = next(x for x in state.verifiers if x.verifier_id == entity_id)
        st.markdown(
            f"- **Origin Family:** `{v.origin_family}`\n"
            f"- **Estimated Cost:** `{v.cost:.2f}`\n"
            f"- **Sensitivity / FPR:** `{v.sensitivity:.2f}` / `{v.fpr:.2f}`\n"
            f"- **Provenance Known:** `{'Yes' if v.provenance_known else 'No (Conservative Exclusion)'}`"
        )
        plan_notes = []
        for cid, plan in state.last_plans.items():
            for ev_row in plan.verifier_evaluations:
                if ev_row.verifier_id == entity_id:
                    tag = "SELECTED" if ev_row.selected else "EXCLUDED"
                    plan_notes.append(f"`{cid}`: `{ev_row.status.value}` ({tag} — {ev_row.reason})")
        if plan_notes:
            st.markdown("**Plan Evaluations:**\n" + "\n".join(f"- {n}" for n in plan_notes))
