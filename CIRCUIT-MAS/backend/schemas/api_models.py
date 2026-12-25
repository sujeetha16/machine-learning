"""Pydantic v2 request and response schemas for the CPATV FastAPI boundary."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AgentCreateRequest(BaseModel):
    agent_id: str
    provider: str = "mock_local"
    capabilities: List[str] = Field(default_factory=lambda: ["SUBMIT_CLAIM", "ATTACH_EVIDENCE"])
    shared_secret: str = "local-secret"


class EvidenceCreateRequest(BaseModel):
    evidence_id: str
    origin_id: str
    content_summary: str
    reliability_prior: float = 0.8
    is_independent_source: bool = True
    source_description: str = ""


class DependencyCreateRequest(BaseModel):
    source_evidence_id: str
    target_evidence_id: str
    relation_type: str
    provenance_record: str = ""
    timestamp_or_event_id: Optional[str] = None
    uncertainty_note: Optional[str] = None


class ClaimCreateRequest(BaseModel):
    claim_id: str
    author_agent_id: str
    statement: str
    prior_belief: float = 0.5
    downstream_impact: float = 1.0
    evidence_ids: List[str] = Field(default_factory=list)


class ManualInterventionRequest(BaseModel):
    claim_id: str
    action: str


class WorkspaceResetRequest(BaseModel):
    total_budget: float = 1.0
    omega_eff: float = 0.65


class CommandRequest(BaseModel):
    command: str


class ExecuteVerificationRequest(BaseModel):
    claim_id: str
    verifier_id: Optional[str] = None
    adapter_id: str = "evidence_integrity_v1"
    authorized: bool = False


class CommandResponse(BaseModel):
    ok: bool
    command_type: str
    target_id: Optional[str] = None
    target_workspace: Optional[str] = None
    highlight_mode: Optional[str] = None
    matched_ids: List[str] = Field(default_factory=list)
    message: str


class GraphNodeDTO(BaseModel):
    id: str
    raw_id: str
    kind: str
    label: str
    x: float
    y: float
    z: float
    status: str
    meta: Dict[str, Any]


class GraphEdgeDTO(BaseModel):
    id: str
    source: str
    target: str
    relation: str
    category: str


class StateSnapshotResponse(BaseModel):
    health: str
    execution_mode: str
    data_origin: str
    demo_loaded: bool
    metrics: Dict[str, Any]
    agents: List[Dict[str, Any]]
    claims: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]
    dependencies: List[Dict[str, Any]]
    verifiers: List[Dict[str, Any]]
    correlation_reports: Dict[str, Dict[str, Any]]
    verification_plans: Dict[str, Dict[str, Any]]
    decisions: Dict[str, Dict[str, Any]]
    graph_nodes: List[GraphNodeDTO]
    graph_edges: List[GraphEdgeDTO]
    audit_events: List[Dict[str, Any]]
    verification_results: List[Dict[str, Any]] = Field(default_factory=list)
    adapters: List[Dict[str, str]] = Field(default_factory=list)
    workspace_id: str = ""
