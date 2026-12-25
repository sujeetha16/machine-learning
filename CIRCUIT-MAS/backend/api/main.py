"""FastAPI application exposing authoritative CPATV v0.1 + v0.2 backend services."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas.api_models import (
    AgentCreateRequest,
    ClaimCreateRequest,
    CommandRequest,
    CommandResponse,
    DependencyCreateRequest,
    EvidenceCreateRequest,
    ExecuteVerificationRequest,
    ManualInterventionRequest,
    StateSnapshotResponse,
    WorkspaceResetRequest,
)
from backend.services.observatory_service import (
    build_causal_propagation_view,
    build_counterfactual_strategies,
    execute_observatory_command,
)
from backend.services.workspace_manager import WorkspaceManager
from cpatv import AgentCapability, CPATVError, DependencyRelationType
from cpatv.ui import (
    add_evidence_dependency,
    apply_manual_intervention,
    load_deterministic_demo_scenario,
    register_evidence_item,
    register_mock_agent,
    run_correlation_analysis,
    run_verification_allocation,
    search_entities,
    submit_claim_through_controller,
    trace_entity_lineage,
)

app = FastAPI(title="CIRCUIT-MAS Neural Nexus API", version="0.6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = WorkspaceManager()


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "OPERATIONAL", "engine": "CPATV_V0_1_V0_2", "mode": "LOCAL_DETERMINISTIC"}


@app.get("/api/state", response_model=StateSnapshotResponse)
def get_state() -> StateSnapshotResponse:
    return manager.build_snapshot()


@app.post("/api/demo/load", response_model=StateSnapshotResponse)
def load_demo() -> StateSnapshotResponse:
    load_deterministic_demo_scenario(manager.state)
    return manager.build_snapshot()


@app.post("/api/workspace/reset", response_model=StateSnapshotResponse)
def reset_workspace(req: WorkspaceResetRequest) -> StateSnapshotResponse:
    try:
        manager.reset(total_budget=req.total_budget, omega_eff=req.omega_eff)
        return manager.build_snapshot()
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agents", response_model=StateSnapshotResponse)
def create_agent(req: AgentCreateRequest) -> StateSnapshotResponse:
    try:
        caps = [AgentCapability(c) for c in req.capabilities]
        register_mock_agent(manager.state, req.agent_id, req.provider, caps, req.shared_secret)
        return manager.build_snapshot()
    except (CPATVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evidence", response_model=StateSnapshotResponse)
def create_evidence(req: EvidenceCreateRequest) -> StateSnapshotResponse:
    try:
        register_evidence_item(
            manager.state,
            req.evidence_id,
            req.origin_id,
            req.content_summary,
            req.reliability_prior,
            req.is_independent_source,
            req.source_description,
        )
        return manager.build_snapshot()
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/dependencies", response_model=StateSnapshotResponse)
def create_dependency(req: DependencyCreateRequest) -> StateSnapshotResponse:
    try:
        rel = DependencyRelationType(req.relation_type)
        add_evidence_dependency(
            manager.state,
            req.source_evidence_id,
            req.target_evidence_id,
            rel,
            req.provenance_record,
            req.timestamp_or_event_id,
            req.uncertainty_note,
        )
        return manager.build_snapshot()
    except (CPATVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/claims", response_model=StateSnapshotResponse)
def create_claim(req: ClaimCreateRequest) -> StateSnapshotResponse:
    try:
        submit_claim_through_controller(
            manager.state,
            req.claim_id,
            req.author_agent_id,
            req.statement,
            req.prior_belief,
            req.downstream_impact,
            req.evidence_ids,
        )
        return manager.build_snapshot()
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/claims/{claim_id}/analyze", response_model=StateSnapshotResponse)
def analyze_claim(claim_id: str) -> StateSnapshotResponse:
    try:
        run_correlation_analysis(manager.state, claim_id)
        return manager.build_snapshot()
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/claims/{claim_id}/allocate", response_model=StateSnapshotResponse)
def allocate_claim(claim_id: str) -> StateSnapshotResponse:
    try:
        run_verification_allocation(manager.state, claim_id)
        return manager.build_snapshot()
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/interventions", response_model=StateSnapshotResponse)
def manual_intervention(req: ManualInterventionRequest) -> StateSnapshotResponse:
    try:
        apply_manual_intervention(manager.state, req.claim_id, req.action)
        return manager.build_snapshot()
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/search")
def search(q: str = "") -> List[Dict[str, str]]:
    return search_entities(manager.state, q)


@app.get("/api/entities/{entity_id}/lineage")
def entity_lineage(entity_id: str) -> Dict[str, List[str]]:
    return trace_entity_lineage(manager.state, entity_id)


@app.get("/api/claims/{claim_id}/propagation")
def claim_propagation(claim_id: str) -> Dict[str, Any]:
    try:
        return build_causal_propagation_view(manager.state, claim_id)
    except (CPATVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/claims/{claim_id}/counterfactuals")
def claim_counterfactuals(claim_id: str) -> Dict[str, Any]:
    try:
        return build_counterfactual_strategies(manager.state, claim_id)
    except (CPATVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/command", response_model=CommandResponse)
def run_command_endpoint(req: CommandRequest) -> CommandResponse:
    try:
        return execute_observatory_command(manager.state, req.command)
    except (CPATVError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/verifications/plans")
def list_verification_plans() -> Dict[str, Any]:
    snap = manager.build_snapshot()
    return {
        "plans": list(snap.verification_plans.values()),
        "adapters": manager.engine.list_adapters(),
    }


@app.get("/api/verifications/plans/{claim_id}")
def get_verification_plan(claim_id: str) -> Dict[str, Any]:
    snap = manager.build_snapshot()
    if claim_id not in snap.verification_plans:
        raise HTTPException(status_code=404, detail=f"No verification plan found for '{claim_id}'.")
    return snap.verification_plans[claim_id]


@app.post("/api/verifications/execute")
def execute_verification(req: ExecuteVerificationRequest) -> Dict[str, Any]:
    s = manager.state
    if req.claim_id not in s.provenance_graph.claims:
        raise HTTPException(status_code=404, detail=f"Unknown claim_id '{req.claim_id}'.")
    plan = s.last_plans.get(req.claim_id) or s.allocator.allocate(
        claim_id=req.claim_id,
        graph=s.provenance_graph,
        available_budget=s.controller.remaining_budget,
        omega_eff=s.omega_eff,
        dependency_graph=s.dependency_graph,
    )
    try:
        res = manager.engine.execute_authorized_plan(
            claim_id=req.claim_id,
            plan=plan,
            provenance_graph=s.provenance_graph,
            dependency_graph=s.dependency_graph,
            adapter_id=req.adapter_id,
            authorized=req.authorized,
            verifier_id=req.verifier_id,
        )
        manager.audit_store.save_execution(manager.workspace_id, res)
        s.controller.logger.log(
            "VERIFICATION_EXECUTED",
            res.verifier_id,
            res.claim_id,
            verification_id=res.verification_id,
            adapter_id=res.adapter_id,
            status=res.execution_status.value,
        )
        manager.audit_store.append_audit_event(
            manager.workspace_id,
            res.verification_id,
            "VERIFICATION_EXECUTED",
            res.verifier_id,
            res.claim_id,
            res.execution_timestamp,
            {"adapter_id": res.adapter_id, "status": res.execution_status.value},
        )
        return {
            "execution": {
                "verification_id": res.verification_id,
                "claim_id": res.claim_id,
                "verifier_id": res.verifier_id,
                "adapter_id": res.adapter_id,
                "execution_status": res.execution_status.value,
                "checks_performed": list(res.checks_performed),
                "evidence_examined": list(res.evidence_examined),
                "findings": [
                    {
                        "finding_id": f.finding_id,
                        "evidence_id": f.evidence_id,
                        "check_name": f.check_name,
                        "classification": f.classification.value,
                        "detail": f.detail,
                        "conflicting_values": list(f.conflicting_values),
                    }
                    for f in res.findings
                ],
                "limitations": list(res.limitations),
                "execution_timestamp": res.execution_timestamp,
                "duration_ms": res.duration_ms,
            },
            "snapshot": manager.build_snapshot().model_dump(),
        }
    except CPATVError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/verifications/results")
def list_verification_results() -> List[Dict[str, Any]]:
    return manager.audit_store.list_executions(manager.workspace_id)


@app.get("/api/verifications/results/{verification_id}")
def get_verification_result(verification_id: str) -> Dict[str, Any]:
    for row in manager.audit_store.list_executions(manager.workspace_id):
        if row["verification_id"] == verification_id:
            return row
    raise HTTPException(status_code=404, detail=f"Unknown verification_id '{verification_id}'.")


@app.get("/api/audit/persistent")
def list_persistent_audit() -> List[Dict[str, Any]]:
    return manager.audit_store.list_audit_events(manager.workspace_id)
