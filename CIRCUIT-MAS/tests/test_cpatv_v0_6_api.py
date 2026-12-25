"""FastAPI backend and 3D Neural Nexus graph-mapping tests for CIRCUIT-MAS v0.6."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.main import app, manager


def test_api_health_demo_reset_and_3d_graph_mapping() -> None:
    manager.reset()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "OPERATIONAL"

    r_demo = client.post("/api/demo/load")
    assert r_demo.status_code == 200
    snap = r_demo.json()
    assert snap["demo_loaded"] is True
    assert snap["metrics"]["agents_registered"] == 5
    assert snap["metrics"]["claims_processed"] == 4
    assert len(snap["graph_nodes"]) >= 10
    assert len(snap["graph_edges"]) >= 8

    # Verify 3D coordinates and verification lifecycle label (never VERIFIED)
    for node in snap["graph_nodes"]:
        assert isinstance(node["x"], float)
        assert isinstance(node["y"], float)
        assert isinstance(node["z"], float)

    plan_alpha = snap["verification_plans"]["claim_alpha"]
    assert plan_alpha["lifecycle_status"] == "VERIFICATION_PLANNED"

    # Search & lineage endpoints
    r_search = client.get("/api/search", params={"q": "E1"})
    assert r_search.status_code == 200
    assert any(item["id"] == "E1" for item in r_search.json())

    r_lineage = client.get("/api/entities/E1/lineage")
    assert r_lineage.status_code == 200
    assert "e_root_wire" in r_lineage.json()["upstream"]

    # Reset workspace
    r_reset = client.post("/api/workspace/reset", json={"total_budget": 1.0, "omega_eff": 0.65})
    assert r_reset.status_code == 200
    assert r_reset.json()["demo_loaded"] is False
    assert r_reset.json()["metrics"]["claims_processed"] == 0


def test_api_crud_and_error_handling() -> None:
    manager.reset()
    client = TestClient(app)

    assert client.post(
        "/api/agents",
        json={"agent_id": "a1", "provider": "mock_local", "capabilities": ["SUBMIT_CLAIM", "ATTACH_EVIDENCE"], "shared_secret": "s1"},
    ).status_code == 200

    # Duplicate agent must return HTTP 400 transparently
    dup_resp = client.post(
        "/api/agents",
        json={"agent_id": "a1", "provider": "mock_local", "capabilities": ["SUBMIT_CLAIM"], "shared_secret": "s2"},
    )
    assert dup_resp.status_code == 400

    assert client.post(
        "/api/evidence",
        json={"evidence_id": "e1", "origin_id": "sec_edgar", "content_summary": "10-K", "reliability_prior": 0.9},
    ).status_code == 200

    claim_resp = client.post(
        "/api/claims",
        json={"claim_id": "c1", "author_agent_id": "a1", "statement": "Revenue up", "prior_belief": 0.5, "downstream_impact": 1.5, "evidence_ids": ["e1"]},
    )
    assert claim_resp.status_code == 200
    assert "c1" in claim_resp.json()["decisions"]

    assert client.post("/api/claims/c1/analyze").status_code == 200
    assert client.post("/api/claims/c1/allocate").status_code == 200
    assert client.post("/api/interventions", json={"claim_id": "c1", "action": "BLOCK"}).status_code == 200
