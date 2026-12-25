"""CIRCUIT-MAS v0.5 — Neural Nexus Command Environment."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cpatv import (
    AgentCapability,
    CPATVError,
    DependencyRelationType,
    InterventionAction,
)
from cpatv.ui.components import (
    NAV_PAGES,
    inject_enterprise_css,
    render_classification_badge,
    render_epistemic_expander,
    render_top_command_bar,
)
from cpatv.ui.inspector import render_contextual_inspector
from cpatv.ui.scenarios import load_deterministic_demo_scenario
from cpatv.ui.services import (
    add_evidence_dependency,
    apply_manual_intervention,
    create_workspace,
    get_chronological_audit_log,
    get_system_metrics,
    register_evidence_item,
    register_mock_agent,
    run_correlation_analysis,
    run_verification_allocation,
    search_entities,
    submit_claim_through_controller,
)
from cpatv.ui.visualization import build_evidence_network_figure

st.set_page_config(
    page_title="CIRCUIT-MAS | Neural Nexus Command Environment",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_enterprise_css()

if "cpatv_state" not in st.session_state:
    st.session_state["cpatv_state"] = create_workspace(total_budget=1.0, omega_eff=0.65)
if "active_page" not in st.session_state:
    st.session_state["active_page"] = NAV_PAGES[0]
if "selected_entity_id" not in st.session_state:
    st.session_state["selected_entity_id"] = None

state = st.session_state["cpatv_state"]
metrics = get_system_metrics(state)

# ---------------------------------------------------------------------------
# Left Sidebar: Navigation + Operational Context
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='font-size:1.05rem;font-weight:700;letter-spacing:0.06em;color:#f8fafc;'>"
        "CIRCUIT-MAS <span style='color:#22d3ee;font-size:0.78rem;'>v0.5</span></div>"
        "<div style='font-size:0.72rem;color:#94a3b8;margin-bottom:8px;'>"
        "Neural Nexus &middot; Lab &middot; Mission Control</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Status: **OPERATIONAL** | Budget: `{state.controller.remaining_budget:.2f}/{state.total_budget:.2f}`"
    )
    st.divider()

    selected_page = st.radio(
        "Navigation",
        NAV_PAGES,
        key="active_page",
        label_visibility="collapsed",
    )

    st.divider()
    if st.button("Load Demo Scenario", use_container_width=True, type="primary"):
        res = load_deterministic_demo_scenario(state)
        if res["loaded"]:
            st.session_state["selected_entity_id"] = "claim_alpha"
            st.session_state["nexus_node_selector"] = "claim_alpha"
            st.success(f"Loaded {len(res['claims'])} demo claims.")
            st.rerun()
        else:
            st.warning("Demo already loaded. Reset workspace first.")

    if st.button("Reset Workspace", use_container_width=True):
        st.session_state["cpatv_state"] = create_workspace(
            total_budget=state.total_budget, omega_eff=state.omega_eff
        )
        st.session_state["selected_entity_id"] = None
        st.session_state["nexus_node_selector"] = "<none>"
        st.rerun()

# Top Command Bar + Compact Command/Search Experience
render_top_command_bar(
    health="OPERATIONAL",
    execution_mode="LOCAL DETERMINISTIC",
    workspace_label=f"{selected_page} | {state.data_origin}",
    session_status=f"BUDGET {state.controller.remaining_budget:.2f}/{state.total_budget:.2f}",
)

cmd_col1, cmd_col2, cmd_col3 = st.columns([1.8, 1.4, 0.8])
search_query = cmd_col1.text_input(
    "Command / Entity Search",
    placeholder="Search agent, claim, evidence, or verifier ID...",
    label_visibility="collapsed",
    key="nexus_search_query",
)
matches = search_entities(state, search_query)
match_options = [f"{m['kind']}: {m['id']} — {m['summary']}" for m in matches]
if match_options:
    chosen_match = cmd_col2.selectbox(
        "Search Results",
        match_options,
        label_visibility="collapsed",
        key="nexus_search_select",
    )
    if cmd_col3.button("Inspect Entity", use_container_width=True):
        chosen_id = chosen_match.split(": ", 1)[1].split(" — ", 1)[0]
        st.session_state["selected_entity_id"] = chosen_id
        st.session_state["nexus_node_selector"] = chosen_id
        st.rerun()
else:
    cmd_col2.caption("No matching entities in active workspace.")

# ---------------------------------------------------------------------------
# 01. OVERVIEW — NEURAL NEXUS COMMAND WORKSPACE (3-Region Layout)
# ---------------------------------------------------------------------------
if selected_page == "01. OVERVIEW":
    cols = st.columns(6)
    kpi_items = [
        ("Agents", metrics["agents_registered"]),
        ("Claims", metrics["claims_processed"]),
        ("Evidence", metrics["evidence_records"]),
        ("Verif. Plans", metrics["verification_plans"]),
        ("Warnings", metrics["provenance_warnings"]),
        ("Audit Events", metrics["audit_events"]),
    ]
    for col, (label, val) in zip(cols, kpi_items):
        col.markdown(
            f"<div class='cm-kpi'><div class='cm-kpi-label'>{label}</div>"
            f"<div class='cm-kpi-val'>{val}</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("")
    col_canvas, col_inspector = st.columns([1.7, 1.0])

    with col_canvas:
        st.markdown("<div class='cm-panel-title'>Central Neural Intelligence Canvas</div>", unsafe_allow_html=True)
        f_col1, f_col2, f_col3 = st.columns([1.4, 1.1, 1.0])
        entity_filter = f_col1.multiselect(
            "Entity Types",
            ["Agent", "Claim", "Evidence", "Verifier"],
            default=["Agent", "Claim", "Evidence", "Verifier"],
            key="nexus_entity_filter",
        )
        highlight_mode = f_col2.selectbox(
            "Trace / Highlight",
            [
                "None",
                "Upstream Trace",
                "Downstream Trace",
                "Shared-Origin Highlight",
                "Unknown-Provenance Highlight",
            ],
            key="nexus_highlight_mode",
        )
        all_selectable = sorted(
            list(state.registry._agents.keys())
            + list(state.provenance_graph.claims.keys())
            + list(state.provenance_graph.evidence.keys())
            + [v.verifier_id for v in state.verifiers]
        )
        node_options = ["<none>"] + all_selectable
        if st.session_state.get("nexus_node_selector") not in node_options:
            st.session_state["nexus_node_selector"] = "<none>"
        chosen_node = f_col3.selectbox(
            "Select Node",
            node_options,
            key="nexus_node_selector",
        )
        st.session_state["selected_entity_id"] = None if chosen_node == "<none>" else chosen_node

        fig = build_evidence_network_figure(
            state,
            selected_node_id=st.session_state["selected_entity_id"],
            include_types=entity_filter,
            highlight_mode=highlight_mode,
            height=520,
        )
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})

    with col_inspector:
        render_contextual_inspector(state, st.session_state.get("selected_entity_id"))
        st.divider()
        st.markdown("<div class='cm-panel-title'>Recent Controller Decisions</div>", unsafe_allow_html=True)
        if state.controller.decisions:
            d_rows = [
                {
                    "Claim": cid,
                    "Action": "VERIF. PLANNED" if dec.action == InterventionAction.VERIFY else dec.action.value,
                    "Verifiers": ", ".join(dec.selected_verifier_ids) or "-",
                }
                for cid, dec in list(state.controller.decisions.items())[-5:]
            ]
            st.dataframe(pd.DataFrame(d_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("No controller decisions recorded yet.")

    with st.expander("Intelligence Activity Stream (Session-Only, Non-Persistent)", expanded=False):
        audit_rows = get_chronological_audit_log(state)
        if audit_rows:
            st.dataframe(pd.DataFrame(audit_rows[-12:][::-1]), use_container_width=True, hide_index=True)
        else:
            st.caption("No activity events recorded yet.")

    render_epistemic_expander()

# ---------------------------------------------------------------------------
# 02. AGENT INTELLIGENCE
# ---------------------------------------------------------------------------
elif selected_page == "02. AGENT INTELLIGENCE":
    st.markdown("<div class='cm-panel-title'>Agent Intelligence &amp; Registry</div>", unsafe_allow_html=True)
    st.caption(
        "HMAC message authentication proves local message integrity; it does NOT establish reasoning correctness."
    )

    col_left, col_right = st.columns([1, 1.5])
    with col_left:
        with st.form("v5_register_agent", clear_on_submit=True):
            st.markdown("**Register Mock Agent**")
            aid = st.text_input("Unique Agent ID", placeholder="e.g., agent_epsilon")
            prov = st.selectbox("Provider Type", ["mock_local"])
            caps = st.multiselect(
                "Authorized Capabilities",
                [c.value for c in AgentCapability],
                default=[AgentCapability.SUBMIT_CLAIM.value, AgentCapability.ATTACH_EVIDENCE.value],
            )
            secret = st.text_input("Shared HMAC Secret", type="password", value="local-secret")
            if st.form_submit_button("Register Agent", type="primary"):
                try:
                    register_mock_agent(state, aid, prov, [AgentCapability(c) for c in caps], secret)
                    st.session_state["selected_entity_id"] = aid
                    st.success(f"Registered '{aid}'.")
                    st.rerun()
                except CPATVError as exc:
                    st.error(f"Registration rejected: {exc}")

    with col_right:
        if state.registry._agents:
            rows = [
                {
                    "Agent ID": a_id,
                    "Provider": ident.provider,
                    "Registered": "YES",
                    "Message Auth": "HMAC-SHA256",
                    "Capabilities": ", ".join(sorted(c.value for c in ident.capabilities)),
                    "Reasoning Verified": "NO (Auth != Truth)",
                    "Claims": sum(1 for cl in state.provenance_graph.claims.values() if cl.author_agent_id == a_id),
                }
                for a_id, ident in state.registry._agents.items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            inspect_aid = st.selectbox("Inspect Agent", sorted(state.registry._agents.keys()))
            render_contextual_inspector(state, inspect_aid)
        else:
            st.info("No agents registered yet.")

# ---------------------------------------------------------------------------
# 03. CLAIM INVESTIGATION
# ---------------------------------------------------------------------------
elif selected_page == "03. CLAIM INVESTIGATION":
    st.markdown("<div class='cm-panel-title'>Claim Investigation Laboratory</div>", unsafe_allow_html=True)
    agent_ids = sorted(state.registry._agents.keys())
    evidence_ids = sorted(state.provenance_graph.evidence.keys())

    col_form, col_inv = st.columns([1, 1.5])
    with col_form:
        with st.form("v5_submit_claim", clear_on_submit=True):
            st.markdown("**Submit Claim via Signed MessageEnvelope**")
            c_id = st.text_input("Claim ID", placeholder="e.g., claim_new_1")
            c_author = st.selectbox("Submitting Agent", agent_ids or ["<no agents>"])
            c_stmt = st.text_area("Claim Statement", placeholder="Atomic claim text...")
            c_prior = st.slider("Prior Belief", 0.0, 1.0, 0.50, 0.01)
            c_impact = st.number_input("Downstream Impact", min_value=0.0, value=1.5, step=0.1)
            c_ev = st.multiselect("Attach Evidence", evidence_ids)
            if st.form_submit_button("Submit Claim", type="primary"):
                if not agent_ids:
                    st.error("Register an agent first.")
                else:
                    try:
                        dec, _, _ = submit_claim_through_controller(
                            state, c_id, c_author, c_stmt, float(c_prior), float(c_impact), c_ev
                        )
                        st.session_state["selected_entity_id"] = dec.claim_id
                        st.success(f"Claim '{dec.claim_id}' processed: {dec.action.value}")
                        st.rerun()
                    except CPATVError as exc:
                        st.error(f"Submission rejected: {exc}")

    with col_inv:
        claim_ids = sorted(state.provenance_graph.claims.keys())
        if claim_ids:
            inv_rows = []
            for cid in claim_ids:
                cl = state.provenance_graph.claims[cid]
                dec = state.controller.decisions.get(cid)
                rep = state.last_reports.get(cid)
                stage = (
                    "Verification Planned (Not Executed)"
                    if dec and dec.action == InterventionAction.VERIFY
                    else (dec.action.value if dec else "Under Analysis")
                )
                inv_rows.append(
                    {
                        "Claim ID": cid,
                        "Agent": cl.author_agent_id,
                        "Prior": f"{cl.prior_belief:.2f}",
                        "Evidence": ", ".join(cl.evidence_ids) or "NONE",
                        "Provenance": rep.classification.value if rep else "-",
                        "Lifecycle": stage,
                    }
                )
            st.dataframe(pd.DataFrame(inv_rows), use_container_width=True, hide_index=True)
            sel_cid = st.selectbox("Inspect Claim", claim_ids)
            render_contextual_inspector(state, sel_cid)
        else:
            st.info("No claims submitted yet.")

# ---------------------------------------------------------------------------
# 04. EVIDENCE NETWORK
# ---------------------------------------------------------------------------
elif selected_page == "04. EVIDENCE NETWORK":
    st.markdown("<div class='cm-panel-title'>Evidence Network &amp; Provenance Graph</div>", unsafe_allow_html=True)
    evidence_ids = sorted(state.provenance_graph.evidence.keys())
    all_nodes = sorted(evidence_ids + list(state.provenance_graph.claims.keys()))

    col_graph, col_detail = st.columns([1.65, 1])
    with col_graph:
        sel_node = st.selectbox("Select Node", ["<none>"] + all_nodes)
        fig = build_evidence_network_figure(
            state,
            selected_node_id=None if sel_node == "<none>" else sel_node,
            height=560,
        )
        st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})

    with col_detail:
        render_contextual_inspector(state, None if sel_node == "<none>" else sel_node)
        with st.expander("Register Evidence / Add Dependency", expanded=False):
            with st.form("v5_reg_ev", clear_on_submit=True):
                e_id = st.text_input("Evidence ID")
                e_org = st.text_input("Origin ID (use 'unknown' if unknown)")
                e_sum = st.text_input("Content Summary")
                e_pri = st.slider("Reliability Prior", 0.0, 1.0, 0.80, 0.01)
                if st.form_submit_button("Register Evidence"):
                    try:
                        register_evidence_item(state, e_id, e_org, e_sum, float(e_pri))
                        st.success(f"Registered '{e_id}'.")
                        st.rerun()
                    except CPATVError as exc:
                        st.error(str(exc))

            if len(evidence_ids) >= 2:
                with st.form("v5_add_dep", clear_on_submit=True):
                    d_src = st.selectbox("Source Evidence", evidence_ids, key="v5_d_src")
                    d_dst = st.selectbox("Target Evidence", evidence_ids, key="v5_d_dst")
                    d_rel = st.selectbox("Relation", [r.value for r in DependencyRelationType])
                    d_rec = st.text_input("Provenance Record")
                    if st.form_submit_button("Add Dependency"):
                        try:
                            add_evidence_dependency(
                                state, d_src, d_dst, DependencyRelationType(d_rel), d_rec
                            )
                            st.success(f"Added {d_src} -> {d_dst}.")
                            st.rerun()
                        except CPATVError as exc:
                            st.error(str(exc))

# ---------------------------------------------------------------------------
# 05. CORRELATION ANALYSIS
# ---------------------------------------------------------------------------
elif selected_page == "05. CORRELATION ANALYSIS":
    st.markdown("<div class='cm-panel-title'>Correlated Evidence Laboratory</div>", unsafe_allow_html=True)
    st.caption("NO_SHARED_ORIGIN_OBSERVED does NOT establish statistical independence. No uncalibrated probabilities emitted.")

    claim_ids = sorted(state.provenance_graph.claims.keys())
    if not claim_ids:
        st.info("No claims available. Load the demo scenario or submit a claim first.")
    else:
        cid = st.selectbox("Select Claim", claim_ids)
        if st.button("Re-Run Correlated Evidence Analysis", type="primary"):
            run_correlation_analysis(state, cid)

        rep = state.last_reports.get(cid) or run_correlation_analysis(state, cid)
        st.markdown(render_classification_badge(rep.classification.value), unsafe_allow_html=True)
        st.markdown(
            f"**Evidence Examined:** `{', '.join(rep.direct_evidence_ids) or 'None'}` | "
            f"**Origin Families:** `{', '.join(rep.origin_families) or 'None'}` | "
            f"**Ancestors:** `{', '.join(rep.all_ancestor_evidence_ids) or 'None'}`"
        )
        if rep.dependency_paths:
            st.code("\n".join(" <- ".join(p) for p in rep.dependency_paths), language="text")
        for w in rep.warnings:
            st.warning(f"[{w.severity}] {w.warning_code}: {w.message}")

# ---------------------------------------------------------------------------
# 06. VERIFICATION CONTROL
# ---------------------------------------------------------------------------
elif selected_page == "06. VERIFICATION CONTROL":
    st.markdown("<div class='cm-panel-title'>Verification Control Center</div>", unsafe_allow_html=True)
    st.caption("VERIFY = VERIFICATION PLANNED / PENDING (external verifier execution is not implemented).")

    claim_ids = sorted(state.provenance_graph.claims.keys())
    if not claim_ids:
        st.info("No claims available for verification allocation.")
    else:
        cid = st.selectbox("Select Claim", claim_ids)
        if st.button("Allocate Verification Plan", type="primary"):
            run_verification_allocation(state, cid)

        plan = state.last_plans.get(cid) or run_verification_allocation(state, cid)
        plan_status = "VERIFICATION PLANNED" if plan.recommended_action == InterventionAction.VERIFY else plan.recommended_action.value
        st.markdown(
            f"**Plan Status:** `{plan_status}` (`{plan.reason}`) | "
            f"**Insufficient Independence:** `{plan.insufficient_independence}` | "
            f"**Budget:** `{state.controller.remaining_budget:.2f}/{state.total_budget:.2f}`"
        )
        v_cost_map = {v.verifier_id: v.cost for v in state.verifiers}
        rows = [
            {
                "Verifier ID": ev.verifier_id,
                "Origin Family": ev.origin_family,
                "Provenance Status": ev.status.value,
                "Est. Cost": f"{v_cost_map.get(ev.verifier_id, 0.0):.2f}",
                "Selected": "YES" if ev.selected else "NO",
                "Reason": ev.reason,
            }
            for ev in plan.verifier_evaluations
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 07. INTERVENTION CENTER
# ---------------------------------------------------------------------------
elif selected_page == "07. INTERVENTION CENTER":
    st.markdown("<div class='cm-panel-title'>Mission Control — Intervention Center</div>", unsafe_allow_html=True)
    claim_ids = sorted(state.provenance_graph.claims.keys())
    if not claim_ids:
        st.info("No claims processed yet.")
    else:
        cid = st.selectbox("Select Claim", claim_ids)
        dec = state.controller.decisions.get(cid)
        if dec:
            st.markdown(
                f"**Controller Action:** `{dec.action.value}` (`{dec.reason}`) | "
                f"**Budget Impact:** `-{dec.allocated_cost:.2f}` (Remaining: `{state.controller.remaining_budget:.2f}`)"
            )
        with st.form("v5_manual_intervention"):
            act = st.selectbox("Human-Approved Manual Intervention", [a.value for a in InterventionAction])
            if st.form_submit_button("Validate Manual Intervention", type="primary"):
                try:
                    val = apply_manual_intervention(state, cid, act)
                    st.success(f"Validated human intervention '{val.value}' for '{cid}'.")
                except CPATVError as exc:
                    st.error(str(exc))

# ---------------------------------------------------------------------------
# 08. AUDIT & TRACEABILITY
# ---------------------------------------------------------------------------
elif selected_page == "08. AUDIT & TRACEABILITY":
    st.markdown("<div class='cm-panel-title'>Chronological Intelligence Activity Stream</div>", unsafe_allow_html=True)
    st.caption("Session-only, non-persistent in-memory logs (not claimed to be cryptographically immutable).")

    rows = get_chronological_audit_log(state)
    if rows:
        ev_types = ["ALL"] + sorted({r["event_type"] for r in rows})
        f_type = st.selectbox("Filter by Event Type", ev_types)
        filtered = rows if f_type == "ALL" else [r for r in rows if r["event_type"] == f_type]
        st.dataframe(pd.DataFrame(filtered), use_container_width=True, hide_index=True)
    else:
        st.info("No audit events recorded yet.")

# ---------------------------------------------------------------------------
# 09. SYSTEM SETTINGS
# ---------------------------------------------------------------------------
elif selected_page == "09. SYSTEM SETTINGS":
    st.markdown("<div class='cm-panel-title'>System Settings &amp; Scientific Boundaries</div>", unsafe_allow_html=True)
    with st.form("v5_settings"):
        new_budget = st.number_input("Workspace Total Budget", min_value=0.0, value=float(state.total_budget), step=0.1)
        new_omega = st.slider("Omission Threshold (omega_eff)", 0.05, 0.99, float(state.omega_eff), 0.01)
        if st.form_submit_button("Apply Settings & Reset Workspace", type="primary"):
            st.session_state["cpatv_state"] = create_workspace(
                total_budget=float(new_budget), omega_eff=float(new_omega)
            )
            st.session_state["selected_entity_id"] = None
            st.success("Applied settings and reset workspace.")
            st.rerun()

    render_epistemic_expander()
