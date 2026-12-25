"""Tests for CIRCUIT-MAS v0.8 Verification Execution Engine, SQLite Store, and FastAPI API."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.api.main import app, manager
from backend.services.audit_store import SQLiteAuditStore
from cpatv import (
    ClaimRecord,
    EdgeType,
    EvidenceDependencyGraph,
    EvidenceRecord,
    FindingClassification,
    InterventionError,
    PropagationAwareVerificationAllocator,
    ProvenanceEdge,
    ProvenanceGraph,
    ValidationError,
    VerifierProfile,
    VerificationExecutionEngine,
    VerificationExecutionStatus,
)


def _make_plan_and_graphs(ev: EvidenceRecord | None = None):
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    if ev is not None:
        pg.add_evidence(ev)
        dg.add_evidence(ev)
        cl = ClaimRecord("c1", "a1", "Claim 1", 0.45, 2.0, evidence_ids=(ev.evidence_id,))
    else:
        cl = ClaimRecord("c1", "a1", "Claim 1", 0.45, 2.0, evidence_ids=())
    pg.add_claim(cl)
    alloc = PropagationAwareVerificationAllocator((VerifierProfile("v1", "sec_edgar", 0.9, 0.05, 0.1),))
    plan = alloc.allocate("c1", pg, 1.0, dependency_graph=dg)
    return pg, dg, plan


def test_integrity_hash_pass_and_mismatch_and_missing_evidence() -> None:
    summary = "Verified 10-K filing"
    good_hash = hashlib.sha256(summary.encode("utf-8")).hexdigest()
    ev_good = EvidenceRecord("e_good", "sec_edgar", summary, 0.9, metadata={"expected_sha256": good_hash})
    pg, dg, plan = _make_plan_and_graphs(ev_good)
    engine = VerificationExecutionEngine()

    res_ok = engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="evidence_integrity_v1", authorized=True)
    assert res_ok.execution_status == VerificationExecutionStatus.COMPLETED
    assert res_ok.findings[0].classification == FindingClassification.CHECK_PASSED

    # Hash mismatch
    ev_bad = EvidenceRecord("e_bad", "sec_edgar", "Altered text", 0.9, metadata={"expected_sha256": good_hash})
    pg2, dg2, plan2 = _make_plan_and_graphs(ev_bad)
    res_bad = VerificationExecutionEngine().execute_authorized_plan("c1", plan2, pg2, dg2, adapter_id="evidence_integrity_v1", authorized=True)
    assert res_bad.execution_status == VerificationExecutionStatus.FAILED
    assert res_bad.findings[0].classification == FindingClassification.CHECK_FAILED

    # Missing evidence -> INCONCLUSIVE
    pg3, dg3, plan3 = _make_plan_and_graphs(None)
    res_inc = VerificationExecutionEngine().execute_authorized_plan("c1", plan3, pg3, dg3, adapter_id="evidence_integrity_v1", authorized=True)
    assert res_inc.execution_status == VerificationExecutionStatus.INCONCLUSIVE


def test_contradiction_structured_conflict_and_provenance_consistency() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e1 = EvidenceRecord("e1", "src_a", "Metric 10", 0.8, metadata={"metric_key": "eps", "metric_value": "1.20"})
    e2 = EvidenceRecord("e2", "src_b", "Metric 15", 0.8, metadata={"metric_key": "eps", "metric_value": "0.85"})
    for ev in (e1, e2):
        pg.add_evidence(ev)
        dg.add_evidence(ev)
    pg.add_claim(ClaimRecord("c1", "a1", "EPS claim", 0.5, 1.5, evidence_ids=("e1", "e2")))
    alloc = PropagationAwareVerificationAllocator((VerifierProfile("v1", "sec_edgar", 0.9, 0.05, 0.1),))
    plan = alloc.allocate("c1", pg, 1.0, dependency_graph=dg)

    engine = VerificationExecutionEngine()
    res_con = engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="contradiction_inspection_v1", authorized=True)
    assert res_con.execution_status == VerificationExecutionStatus.FAILED
    assert res_con.findings[0].classification == FindingClassification.CHECK_FAILED

    res_dep = engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="cross_source_dependency_v1", authorized=True)
    assert res_dep.execution_status == VerificationExecutionStatus.COMPLETED


def test_authorization_duplicate_and_unknown_adapter_guards() -> None:
    ev = EvidenceRecord("e1", "sec_edgar", "Summary", 0.9)
    pg, dg, plan = _make_plan_and_graphs(ev)
    engine = VerificationExecutionEngine()

    with pytest.raises(InterventionError):
        engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="evidence_integrity_v1", authorized=False)

    with pytest.raises(ValidationError):
        engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="unknown_adapter", authorized=True)

    engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="evidence_completeness_v1", authorized=True)
    with pytest.raises(ValidationError):
        engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="evidence_completeness_v1", authorized=True)


def test_sqlite_persistence_and_fastapi_verification_endpoints(tmp_path: Path) -> None:
    db_file = tmp_path / "test_audit.db"
    store = SQLiteAuditStore(db_path=db_file)
    ev = EvidenceRecord("e1", "sec_edgar", "Filing", 0.9)
    pg, dg, plan = _make_plan_and_graphs(ev)
    engine = VerificationExecutionEngine()
    res = engine.execute_authorized_plan("c1", plan, pg, dg, adapter_id="provenance_consistency_v1", authorized=True)

    store.save_execution("ws_test_1", res)
    assert len(store.list_executions("ws_test_1")) == 1
    assert len(store.list_executions("ws_other")) == 0

    manager.reset()
    client = TestClient(app)
    client.post("/api/demo/load")

    r_plans = client.get("/api/verifications/plans")
    assert r_plans.status_code == 200
    assert len(r_plans.json()["adapters"]) == 5

    # Unauthorized execution must fail with 400
    r_unauth = client.post(
        "/api/verifications/execute",
        json={"claim_id": "claim_alpha", "adapter_id": "evidence_integrity_v1", "authorized": False},
    )
    assert r_unauth.status_code == 400

    # Authorized execution succeeds & persists
    r_exec = client.post(
        "/api/verifications/execute",
        json={"claim_id": "claim_alpha", "adapter_id": "provenance_consistency_v1", "authorized": True},
    )
    assert r_exec.status_code == 200
    vid = r_exec.json()["execution"]["verification_id"]
    assert client.get(f"/api/verifications/results/{vid}").status_code == 200
    assert len(client.get("/api/audit/persistent").json()) >= 1
