"""Workspace state manager and 3D graph serializer for FastAPI."""

from __future__ import annotations

from typing import Any, Dict, List
import uuid

import networkx as nx

from backend.schemas.api_models import GraphEdgeDTO, GraphNodeDTO, StateSnapshotResponse
from backend.services.audit_store import SQLiteAuditStore
from cpatv import InterventionAction
from cpatv.ui import CPATVWorkspaceState, create_workspace, get_chronological_audit_log, get_system_metrics, trace_entity_lineage
from cpatv.verification_engine import VerificationExecutionEngine


class WorkspaceManager:
    """Workspace-isolated manager for the authoritative CPATV + Verification Execution Engine."""

    def __init__(self, db_path: str = "cpatv_audit.db") -> None:
        self.workspace_id: str = f"ws-{uuid.uuid4().hex[:10]}"
        self.state: CPATVWorkspaceState = create_workspace(total_budget=1.0, omega_eff=0.65)
        self.engine: VerificationExecutionEngine = VerificationExecutionEngine()
        self.audit_store: SQLiteAuditStore = SQLiteAuditStore(db_path=db_path)

    def reset(self, total_budget: float = 1.0, omega_eff: float = 0.65) -> CPATVWorkspaceState:
        self.workspace_id = f"ws-{uuid.uuid4().hex[:10]}"
        self.state = create_workspace(total_budget=total_budget, omega_eff=omega_eff)
        self.engine = VerificationExecutionEngine()
        return self.state

    def build_snapshot(self) -> StateSnapshotResponse:
        s = self.state
        metrics = get_system_metrics(s)

        agents = [
            {
                "agent_id": aid,
                "provider": ident.provider,
                "active": ident.active,
                "auth_mode": "HMAC-SHA256",
                "last_seq": s.registry._last_seq.get(aid, 0),
                "capabilities": sorted(c.value for c in ident.capabilities),
                "submitted_claims": [
                    cid for cid, cl in s.provenance_graph.claims.items() if cl.author_agent_id == aid
                ],
            }
            for aid, ident in sorted(s.registry._agents.items())
        ]

        claims = [
            {
                "claim_id": cid,
                "author_agent_id": cl.author_agent_id,
                "statement": cl.statement,
                "prior_belief": cl.prior_belief,
                "downstream_impact": cl.downstream_impact,
                "evidence_ids": list(cl.evidence_ids),
            }
            for cid, cl in sorted(s.provenance_graph.claims.items())
        ]

        evidence = []
        for eid, ev in sorted(s.provenance_graph.evidence.items()):
            lineage = trace_entity_lineage(s, eid)
            is_unk = (
                ev.origin_id.strip().lower() in {"", "unknown", "unspecified", "none", "n/a"}
                or not ev.is_independent_source
            )
            evidence.append(
                {
                    "evidence_id": eid,
                    "origin_id": ev.origin_id,
                    "content_summary": ev.content_summary,
                    "reliability_prior": ev.reliability_prior,
                    "is_independent_source": ev.is_independent_source,
                    "unknown_provenance": is_unk,
                    "metadata": dict(ev.metadata),
                    "ancestors": lineage["upstream"],
                    "descendants": lineage["descendants"] if "descendants" in lineage else lineage["downstream"],
                    "paths": [
                        list(p)
                        for p in (
                            s.dependency_graph.trace_dependency_paths(eid)
                            if eid in s.dependency_graph.evidence
                            else ()
                        )
                    ],
                }
            )

        dependencies = [
            {
                "source_evidence_id": de.source_evidence_id,
                "target_evidence_id": de.target_evidence_id,
                "relation_type": de.relation_type.value,
                "provenance_record": de.provenance_record,
                "timestamp_or_event_id": de.timestamp_or_event_id,
                "uncertainty_note": de.uncertainty_note,
            }
            for de in s.dependency_graph.edges
        ]

        correlation_reports: Dict[str, Dict[str, Any]] = {}
        for cid, rep in s.last_reports.items():
            correlation_reports[cid] = {
                "claim_id": rep.claim_id,
                "classification": rep.classification.value,
                "direct_evidence_ids": list(rep.direct_evidence_ids),
                "direct_origins": list(rep.direct_origins),
                "all_ancestor_evidence_ids": list(rep.all_ancestor_evidence_ids),
                "origin_families": list(rep.origin_families),
                "shared_origin_claims": {k: list(v) for k, v in rep.shared_origin_claims.items()},
                "warnings": [
                    {
                        "warning_code": w.warning_code,
                        "severity": w.severity,
                        "involved_evidence_ids": list(w.involved_evidence_ids),
                        "shared_ancestors": list(w.shared_ancestors),
                        "message": w.message,
                    }
                    for w in rep.warnings
                ],
                "dependency_paths": [list(p) for p in rep.dependency_paths],
                "reasons": list(rep.reasons),
            }

        verification_plans: Dict[str, Dict[str, Any]] = {}
        for cid, plan in s.last_plans.items():
            status_str = (
                "VERIFICATION_PLANNED"
                if plan.recommended_action == InterventionAction.VERIFY
                else plan.recommended_action.value
            )
            verification_plans[cid] = {
                "claim_id": plan.claim_id,
                "selected_verifier_ids": [v.verifier_id for v in plan.selected_verifiers],
                "total_cost": plan.total_cost,
                "effective_independent_origins": plan.effective_independent_origins,
                "recommended_action": plan.recommended_action.value,
                "lifecycle_status": status_str,
                "reason": plan.reason,
                "insufficient_independence": plan.insufficient_independence,
                "evaluations": [
                    {
                        "verifier_id": ev.verifier_id,
                        "origin_family": ev.origin_family,
                        "status": ev.status.value,
                        "selected": ev.selected,
                        "reason": ev.reason,
                        "overlapping_origins": list(ev.overlapping_origins),
                        "overlapping_ancestors": list(ev.overlapping_ancestors),
                    }
                    for ev in plan.verifier_evaluations
                ],
            }

        decisions: Dict[str, Dict[str, Any]] = {
            cid: {
                "claim_id": dec.claim_id,
                "action": dec.action.value,
                "reason": dec.reason,
                "selected_verifier_ids": list(dec.selected_verifier_ids),
                "allocated_cost": dec.allocated_cost,
                "effective_independent_origins": dec.effective_independent_origins,
                "shared_origin_claims": list(dec.shared_origin_claims),
                "contradictions_detected": dec.contradictions_detected,
            }
            for cid, dec in s.controller.decisions.items()
        }

        verifiers = [
            {
                "verifier_id": v.verifier_id,
                "origin_family": v.origin_family,
                "sensitivity": v.sensitivity,
                "fpr": v.fpr,
                "cost": v.cost,
                "provenance_known": v.provenance_known,
                "evidence_ids": list(v.evidence_ids),
            }
            for v in s.verifiers
        ]

        graph_nodes, graph_edges = self._build_3d_graph(s, evidence, decisions)
        exec_results = self.audit_store.list_executions(self.workspace_id)

        return StateSnapshotResponse(
            health="OPERATIONAL",
            execution_mode="LOCAL_DETERMINISTIC",
            data_origin=s.data_origin,
            demo_loaded=s.demo_loaded,
            metrics=metrics,
            agents=agents,
            claims=claims,
            evidence=evidence,
            dependencies=dependencies,
            verifiers=verifiers,
            correlation_reports=correlation_reports,
            verification_plans=verification_plans,
            decisions=decisions,
            graph_nodes=graph_nodes,
            graph_edges=graph_edges,
            audit_events=get_chronological_audit_log(s),
            verification_results=exec_results,
            adapters=self.engine.list_adapters(),
            workspace_id=self.workspace_id,
        )

    def _build_3d_graph(
        self,
        s: CPATVWorkspaceState,
        evidence_list: List[Dict[str, Any]],
        decisions: Dict[str, Any],
    ) -> tuple[List[GraphNodeDTO], List[GraphEdgeDTO]]:
        g = nx.DiGraph()
        unk_set = {e["evidence_id"] for e in evidence_list if e["unknown_provenance"]}

        for aid, ident in s.registry._agents.items():
            g.add_node(f"agent:{aid}", raw_id=aid, kind="Agent", label=aid, status="HMAC_ACTIVE", meta={"provider": ident.provider})
        for ev in evidence_list:
            eid = ev["evidence_id"]
            kind = "EvidenceUnknown" if eid in unk_set else "Evidence"
            g.add_node(eid, raw_id=eid, kind=kind, label=eid, status="UNKNOWN_PROVENANCE" if eid in unk_set else "DOCUMENTED", meta={"origin_id": ev["origin_id"]})
        exec_by_claim: Dict[str, str] = {}
        for r in self.engine.results.values():
            exec_by_claim[r.claim_id] = r.execution_status.value
        for cid, cl in s.provenance_graph.claims.items():
            dec = decisions.get(cid)
            act = exec_by_claim.get(cid) or (dec["action"] if dec else "UNDER_ANALYSIS")
            g.add_node(cid, raw_id=cid, kind="Claim", label=cid, status=act, meta={"author": cl.author_agent_id, "prior": cl.prior_belief})
            if f"agent:{cl.author_agent_id}" in g:
                g.add_edge(f"agent:{cl.author_agent_id}", cid, relation="SUBMITTED_BY", category="agent")
        for v in s.verifiers:
            vid = f"verifier:{v.verifier_id}"
            g.add_node(vid, raw_id=v.verifier_id, kind="Verifier", label=v.verifier_id, status="PROVENANCE_UNKNOWN" if not v.provenance_known else "CANDIDATE", meta={"origin_family": v.origin_family, "cost": v.cost})
            for cid, plan in s.last_plans.items():
                if cid in g and any(sv.verifier_id == v.verifier_id for sv in plan.selected_verifiers):
                    g.add_edge(vid, cid, relation="VERIFICATION_PLANNED", category="verification")

        for pe in s.provenance_graph.edges:
            if pe.source_node in g and pe.target_node in g:
                g.add_edge(pe.source_node, pe.target_node, relation=pe.edge_type.value, category="provenance")
        for de in s.dependency_graph.edges:
            if de.source_evidence_id in g and de.target_evidence_id in g:
                g.add_edge(de.source_evidence_id, de.target_evidence_id, relation=de.relation_type.value, category="dependency")

        if g.number_of_nodes() == 0:
            return [], []

        # Deterministic 4-layer spatial organization: Agents -> Claims -> Evidence -> Verifiers
        layer_groups: Dict[float, List[str]] = {-7.5: [], -2.5: [], 2.5: [], 7.5: []}
        for n, d in sorted(g.nodes(data=True)):
            kind = d["kind"]
            if kind == "Agent":
                layer_groups[-7.5].append(n)
            elif kind == "Claim":
                layer_groups[-2.5].append(n)
            elif kind in ("Evidence", "EvidenceUnknown"):
                layer_groups[2.5].append(n)
            else:
                layer_groups[7.5].append(n)

        pos: Dict[str, tuple[float, float, float]] = {}
        for lx, group_nodes in layer_groups.items():
            count = len(group_nodes)
            for idx, n in enumerate(group_nodes):
                y_offset = (idx - (count - 1) / 2.0) * 2.1
                z_offset = ((idx % 3) - 1) * 1.15
                pos[n] = (lx, y_offset, z_offset)

        nodes_dto = [
            GraphNodeDTO(
                id=n,
                raw_id=d["raw_id"],
                kind=d["kind"],
                label=d["label"],
                x=float(pos[n][0]),
                y=float(pos[n][1]),
                z=float(pos[n][2]),
                status=d["status"],
                meta=d["meta"],
            )
            for n, d in g.nodes(data=True)
        ]
        edges_dto = [
            GraphEdgeDTO(
                id=f"{u}->{v}:{d['relation']}",
                source=u,
                target=v,
                relation=d["relation"],
                category=d["category"],
            )
            for u, v, d in g.edges(data=True)
        ]
        return nodes_dto, edges_dto
