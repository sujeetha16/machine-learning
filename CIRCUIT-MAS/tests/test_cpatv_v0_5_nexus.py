"""Tests for CIRCUIT-MAS v0.5 Neural Nexus Command Environment."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from cpatv.ui import (
    create_workspace,
    get_entity_kind,
    load_deterministic_demo_scenario,
    search_entities,
    trace_entity_lineage,
)
from cpatv.ui.visualization import build_evidence_network_figure

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_search_entities_kind_and_lineage() -> None:
    ws = create_workspace()
    load_deterministic_demo_scenario(ws)

    assert get_entity_kind(ws, "agent_alpha") == "Agent"
    assert get_entity_kind(ws, "claim_alpha") == "Claim"
    assert get_entity_kind(ws, "E1") == "Evidence"
    assert get_entity_kind(ws, "v_sec_edgar") == "Verifier"
    assert get_entity_kind(ws, "nonexistent") is None

    hits = search_entities(ws, "alpha")
    hit_ids = {h["id"] for h in hits}
    assert {"agent_alpha", "claim_alpha"}.issubset(hit_ids)

    lineage = trace_entity_lineage(ws, "E1")
    assert "e_root_wire" in lineage["upstream"]
    assert "claim_alpha" in lineage["downstream"]


def test_neural_canvas_filters_and_highlight_modes() -> None:
    ws = create_workspace()
    load_deterministic_demo_scenario(ws)

    for mode in (
        "None",
        "Upstream Trace",
        "Downstream Trace",
        "Shared-Origin Highlight",
        "Unknown-Provenance Highlight",
    ):
        fig = build_evidence_network_figure(
            ws,
            selected_node_id="E1",
            include_types=["Agent", "Claim", "Evidence", "Verifier"],
            highlight_mode=mode,
        )
        assert len(fig.data) > 0

    fig_filtered = build_evidence_network_figure(
        ws,
        selected_node_id="E1",
        include_types=["Evidence"],
        highlight_mode="None",
    )
    trace_names = {t.name for t in fig_filtered.data}
    assert "Agent" not in trace_names
    assert "Verifier" not in trace_names


def test_apptest_neural_nexus_search_and_inspector_selection() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    [b for b in at.sidebar.button if b.label == "Load Demo Scenario"][0].click().run()
    assert not at.exception
    assert at.session_state["selected_entity_id"] == "claim_alpha"

    # Search for E2 and click Inspect Entity
    at.text_input(key="nexus_search_query").set_value("E2").run()
    assert not at.exception
    inspect_btns = [b for b in at.button if b.label == "Inspect Entity"]
    assert len(inspect_btns) == 1
    inspect_btns[0].click().run()
    assert not at.exception
    assert at.session_state["selected_entity_id"] == "E2"

    # Switch highlight mode to Upstream Trace
    at.selectbox(key="nexus_highlight_mode").set_value("Upstream Trace").run()
    assert not at.exception
