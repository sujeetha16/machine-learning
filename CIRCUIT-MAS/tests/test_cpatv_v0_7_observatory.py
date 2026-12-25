"""Tests for CIRCUIT-MAS v0.7 Autonomous Intelligence Observatory."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.main import app, manager


def test_layered_3d_coordinates_and_causal_propagation_endpoint() -> None:
    manager.reset()
    client = TestClient(app)
    snap = client.post("/api/demo/load").json()

    x_by_kind = {n["kind"]: n["x"] for n in snap["graph_nodes"]}
    assert x_by_kind["Agent"] == -7.5
    assert x_by_kind["Claim"] == -2.5
    assert x_by_kind["Evidence"] == 2.5
    assert x_by_kind["Verifier"] == 7.5

    r_prop = client.get("/api/claims/claim_alpha/propagation")
    assert r_prop.status_code == 200
    prop = r_prop.json()
    assert prop["claim_id"] == "claim_alpha"
    assert prop["classification"] == "CONFIRMED_SHARED_ORIGIN"
    assert "e_root_wire" in prop["all_ancestor_evidence_ids"]
    assert "not prove causal influence" in prop["remaining_uncertainty"].lower()


def test_counterfactual_workbench_endpoint() -> None:
    manager.reset()
    client = TestClient(app)
    client.post("/api/demo/load")

    r_cf = client.get("/api/claims/claim_alpha/counterfactuals")
    assert r_cf.status_code == 200
    cf = r_cf.json()
    assert cf["claim_id"] == "claim_alpha"
    ids = [s["strategy_id"] for s in cf["strategies"]]
    assert ids == [
        "NO_VERIFICATION",
        "SINGLE_DISTINCT_VERIFIER",
        "MULTI_DISTINCT_VERIFIERS",
        "REQUEST_EVIDENCE",
        "ABSTAIN",
    ]
    single = cf["strategies"][1]
    assert single["basis"] == "ACTUAL_ALLOCATOR_OUTPUT"
    assert single["controller_action"] == "VERIFICATION_PLANNED"
    assert "v_reuters_wire" not in single["selected_verifiers"]


def test_observatory_command_interface() -> None:
    manager.reset()
    client = TestClient(app)
    client.post("/api/demo/load")

    for cmd, expected_type in (
        ("Find agent_alpha", "FIND_ENTITY"),
        ("Investigate claim_alpha", "INVESTIGATE_CLAIM"),
        ("Trace upstream E1", "TRACE_UPSTREAM"),
        ("Trace downstream e_root_wire", "TRACE_DOWNSTREAM"),
        ("Show shared evidence origins", "HIGHLIGHT_SHARED_ORIGINS"),
        ("Show unknown provenance", "HIGHLIGHT_UNKNOWN_PROVENANCE"),
        ("Inspect verifier v_sec_edgar", "INSPECT_VERIFIER"),
    ):
        resp = client.post("/api/command", json={"command": cmd})
        assert resp.status_code == 200, f"Failed on {cmd}: {resp.text}"
        assert resp.json()["command_type"] == expected_type

    bad = client.post("/api/command", json={"command": "Do magic"})
    assert bad.status_code == 400
