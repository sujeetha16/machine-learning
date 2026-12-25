"""Application and UI integration tests for CIRCUIT-MAS CPATV v0.3."""

from __future__ import annotations

import pytest

from cpatv import (
    AgentCapability,
    CorrelationClassification,
    DependencyRelationType,
    IdentityError,
    InterventionAction,
    InterventionError,
    ProvenanceError,
    ValidationError,
    VerifierProvenanceStatus,
)
from cpatv.ui import (
    add_evidence_dependency,
    apply_manual_intervention,
    create_workspace,
    get_chronological_audit_log,
    get_system_metrics,
    load_deterministic_demo_scenario,
    register_evidence_item,
    register_mock_agent,
    run_correlation_analysis,
    run_verification_allocation,
    submit_claim_through_controller,
)
from cpatv.ui.visualization import build_evidence_network_figure


def test_app_and_ui_imports() -> None:
    import cpatv.ui.components as components
    import cpatv.ui.scenarios as scenarios
    import cpatv.ui.services as services
    import cpatv.ui.state as state
    import cpatv.ui.visualization as visualization

    assert hasattr(components, "inject_dark_theme_css")
    assert hasattr(scenarios, "load_deterministic_demo_scenario")
    assert hasattr(services, "create_workspace")
    assert hasattr(state, "CPATVWorkspaceState")
    assert hasattr(visualization, "build_evidence_network_figure")


def test_workspace_isolation_and_demo_reset() -> None:
    ws1 = create_workspace(total_budget=1.0, omega_eff=0.65)
    ws2 = create_workspace(total_budget=1.0, omega_eff=0.65)

    res = load_deterministic_demo_scenario(ws1)
    assert res["loaded"] is True
    assert len(ws1.provenance_graph.claims) == 4
    assert len(ws2.provenance_graph.claims) == 0

    # Reloading demo without reset should be a safe no-op
    res_again = load_deterministic_demo_scenario(ws1)
    assert res_again["loaded"] is False

    # Reset creates clean workspace state
    ws1_reset = create_workspace(total_budget=1.0, omega_eff=0.65)
    assert ws1_reset.demo_loaded is False
    assert get_system_metrics(ws1_reset)["claims_processed"] == 0


def test_agent_evidence_dependency_claim_and_audit_integration() -> None:
    ws = create_workspace(total_budget=1.0, omega_eff=0.65)

    register_mock_agent(
        ws,
        "agent_1",
        "mock_local",
        (AgentCapability.SUBMIT_CLAIM, AgentCapability.ATTACH_EVIDENCE),
        "secret-1",
    )
    with pytest.raises(IdentityError):
        register_mock_agent(ws, "agent_1", "mock_local", (AgentCapability.SUBMIT_CLAIM,), "dup")

    register_evidence_item(ws, "e_root", "reuters_wire", "Root wire", 0.85)
    register_evidence_item(ws, "e_copy", "blog_b", "Blog copy", 0.70)
    add_evidence_dependency(
        ws,
        "e_root",
        "e_copy",
        DependencyRelationType.REPRODUCED_FROM,
        "mirror_log",
    )
    with pytest.raises(ProvenanceError):
        add_evidence_dependency(
            ws,
            "e_copy",
            "e_root",
            DependencyRelationType.DIRECTLY_DERIVED_FROM,
            "cycle",
        )

    dec, rep, plan = submit_claim_through_controller(
        ws,
        claim_id="c1",
        author_agent_id="agent_1",
        statement="Claim backed by e_copy",
        prior_belief=0.45,
        downstream_impact=2.0,
        evidence_ids=("e_copy",),
    )
    assert dec.claim_id == "c1"
    assert "e_root" in rep.all_ancestor_evidence_ids
    eval_map = {ev.verifier_id: ev for ev in plan.verifier_evaluations}
    assert eval_map["v_reuters_wire"].status == VerifierProvenanceStatus.PROVENANCE_OVERLAPPING
    assert eval_map["v_unknown_src"].status == VerifierProvenanceStatus.PROVENANCE_UNKNOWN
    assert eval_map["v_sec_edgar"].status == VerifierProvenanceStatus.PROVENANCE_DISTINCT

    # Repeated claim submission with same claim_id must be rejected cleanly
    with pytest.raises(ProvenanceError):
        submit_claim_through_controller(
            ws,
            claim_id="c1",
            author_agent_id="agent_1",
            statement="Duplicate claim ID",
            prior_belief=0.5,
            evidence_ids=("e_copy",),
        )

    # Missing evidence claim handled cleanly
    dec_no_ev, rep_no_ev, _ = submit_claim_through_controller(
        ws,
        claim_id="c_no_ev",
        author_agent_id="agent_1",
        statement="No evidence claim",
        prior_belief=0.5,
        evidence_ids=(),
    )
    assert rep_no_ev.classification == CorrelationClassification.INSUFFICIENT_PROVENANCE

    # Invalid input and unknown manual intervention
    with pytest.raises(ValidationError):
        submit_claim_through_controller(
            ws,
            claim_id="c_bad",
            author_agent_id="agent_1",
            statement="Invalid prior",
            prior_belief=1.5,
        )
    assert apply_manual_intervention(ws, "c1", InterventionAction.BLOCK) == InterventionAction.BLOCK
    with pytest.raises(InterventionError):
        apply_manual_intervention(ws, "missing_claim", InterventionAction.ALLOW)

    audit = get_chronological_audit_log(ws)
    assert any(row["event_type"] == "AGENT_REGISTERED" for row in audit)
    assert any(row["event_type"] == "CLAIM_SUBMISSION_REJECTED" for row in audit)
    assert any(row["event_type"] == "MANUAL_INTERVENTION_VALIDATED" for row in audit)


def test_deterministic_demo_scenario_and_plotly_network() -> None:
    ws = create_workspace(total_budget=1.0, omega_eff=0.65)
    load_deterministic_demo_scenario(ws)

    rep_alpha = run_correlation_analysis(ws, "claim_alpha")
    rep_beta = run_correlation_analysis(ws, "claim_beta")
    rep_gamma = run_correlation_analysis(ws, "claim_gamma")
    rep_delta = run_correlation_analysis(ws, "claim_delta")

    assert rep_alpha.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert "claim_beta" in rep_alpha.shared_origin_claims
    assert rep_beta.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert rep_gamma.classification == CorrelationClassification.POSSIBLE_SHARED_ORIGIN
    assert rep_delta.classification == CorrelationClassification.NO_SHARED_ORIGIN_OBSERVED

    plan_alpha = run_verification_allocation(ws, "claim_alpha")
    assert plan_alpha.recommended_action == InterventionAction.VERIFY
    assert "v_reuters_wire" not in [v.verifier_id for v in plan_alpha.selected_verifiers]

    fig = build_evidence_network_figure(ws, selected_node_id="e_root_reuters")
    assert len(fig.data) > 0
