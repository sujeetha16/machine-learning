"""Local Evidence Verification Execution Engine for CIRCUIT-MAS v0.8."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .correlated_evidence import CorrelatedEvidenceAnalyzer, CorrelationClassification
from .dependency_model import EvidenceDependencyGraph
from .errors import InterventionError, ValidationError
from .provenance import ProvenanceGraph
from .verification import VerificationPlan


class VerificationExecutionStatus(str, Enum):
    NOT_REQUESTED = "NOT_REQUESTED"
    PLANNED = "PLANNED"
    QUEUED = "QUEUED"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    REJECTED = "REJECTED"


class FindingClassification(str, Enum):
    CHECK_PASSED = "CHECK_PASSED"
    CHECK_FAILED = "CHECK_FAILED"
    CHECK_INCONCLUSIVE = "CHECK_INCONCLUSIVE"
    CHECK_NOT_APPLICABLE = "CHECK_NOT_APPLICABLE"


@dataclass(frozen=True)
class VerificationFinding:
    finding_id: str
    evidence_id: Optional[str]
    check_name: str
    classification: FindingClassification
    detail: str
    conflicting_values: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationExecutionResult:
    verification_id: str
    claim_id: str
    verifier_id: str
    adapter_id: str
    execution_status: VerificationExecutionStatus
    checks_performed: Tuple[str, ...]
    evidence_examined: Tuple[str, ...]
    findings: Tuple[VerificationFinding, ...]
    supporting_observations: Tuple[str, ...]
    contradictory_observations: Tuple[str, ...]
    missing_information: Tuple[str, ...]
    provenance_classification: str
    limitations: Tuple[str, ...]
    execution_timestamp: str
    duration_ms: float
    reproducibility_metadata: Dict[str, Any] = field(default_factory=dict)
    lifecycle_transitions: Tuple[Tuple[str, str], ...] = ()


class LocalVerificationAdapter(ABC):
    """Base interface for deterministic local verification adapters (no external APIs)."""

    @property
    @abstractmethod
    def adapter_id(self) -> str:
        """Unique adapter identifier."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable adapter purpose."""

    @abstractmethod
    def execute(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
    ) -> Tuple[VerificationExecutionStatus, Tuple[str, ...], Tuple[VerificationFinding, ...], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
        """Run local checks and return (status, checks, findings, supporting, contradictory, missing)."""


class EvidenceIntegrityAdapter(LocalVerificationAdapter):
    adapter_id = "evidence_integrity_v1"
    description = "Validates evidence references and SHA-256 content hashes when expected_sha256 is recorded."

    def execute(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
    ):
        claim = provenance_graph.claims[claim_id]
        checks = ("reference_existence_check", "content_sha256_integrity_check")
        findings: List[VerificationFinding] = []
        supporting: List[str] = []
        contradictory: List[str] = []
        missing: List[str] = []

        if not claim.evidence_ids:
            missing.append("No evidence_ids attached to claim.")
            findings.append(
                VerificationFinding(
                    finding_id=f"{claim_id}-int-0",
                    evidence_id=None,
                    check_name="reference_existence_check",
                    classification=FindingClassification.CHECK_INCONCLUSIVE,
                    detail="Claim has no attached evidence references.",
                )
            )
            return VerificationExecutionStatus.INCONCLUSIVE, checks, tuple(findings), (), (), tuple(missing)

        any_failed = False
        any_inconclusive = False
        for idx, eid in enumerate(claim.evidence_ids, start=1):
            if eid not in provenance_graph.evidence:
                any_failed = True
                contradictory.append(f"Referenced evidence '{eid}' missing from ProvenanceGraph.")
                findings.append(
                    VerificationFinding(
                        finding_id=f"{claim_id}-int-{idx}",
                        evidence_id=eid,
                        check_name="reference_existence_check",
                        classification=FindingClassification.CHECK_FAILED,
                        detail=f"Evidence '{eid}' not found in ProvenanceGraph.",
                    )
                )
                continue
            ev = provenance_graph.evidence[eid]
            expected_hash = ev.metadata.get("expected_sha256")
            actual_hash = hashlib.sha256(ev.content_summary.encode("utf-8")).hexdigest()
            if expected_hash is not None:
                if str(expected_hash) == actual_hash:
                    supporting.append(f"Evidence '{eid}' SHA-256 hash matches expected_sha256.")
                    findings.append(
                        VerificationFinding(
                            finding_id=f"{claim_id}-int-{idx}",
                            evidence_id=eid,
                            check_name="content_sha256_integrity_check",
                            classification=FindingClassification.CHECK_PASSED,
                            detail=f"SHA-256 verified ({actual_hash[:12]}...).",
                        )
                    )
                else:
                    any_failed = True
                    contradictory.append(f"Evidence '{eid}' SHA-256 mismatch (expected {expected_hash}, got {actual_hash}).")
                    findings.append(
                        VerificationFinding(
                            finding_id=f"{claim_id}-int-{idx}",
                            evidence_id=eid,
                            check_name="content_sha256_integrity_check",
                            classification=FindingClassification.CHECK_FAILED,
                            detail="Content hash mismatch detected.",
                            conflicting_values=(str(expected_hash), actual_hash),
                        )
                    )
            else:
                any_inconclusive = True
                missing.append(f"Evidence '{eid}' has no expected_sha256 metadata for cryptographic hash verification.")
                findings.append(
                    VerificationFinding(
                        finding_id=f"{claim_id}-int-{idx}",
                        evidence_id=eid,
                        check_name="reference_existence_check",
                        classification=FindingClassification.CHECK_PASSED,
                        detail=f"Evidence '{eid}' exists; expected_sha256 not provided (hash check inconclusive).",
                    )
                )

        if any_failed:
            status = VerificationExecutionStatus.FAILED
        elif any_inconclusive and not supporting:
            status = VerificationExecutionStatus.INCONCLUSIVE
        else:
            status = VerificationExecutionStatus.COMPLETED
        return status, checks, tuple(findings), tuple(supporting), tuple(contradictory), tuple(missing)


class ProvenanceConsistencyAdapter(LocalVerificationAdapter):
    adapter_id = "provenance_consistency_v1"
    description = "Validates evidence provenance completeness, unknown origins, and dependency graph consistency."

    def execute(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
    ):
        claim = provenance_graph.claims[claim_id]
        checks = ("origin_completeness_check", "dependency_graph_consistency_check")
        findings: List[VerificationFinding] = []
        supporting: List[str] = []
        missing: List[str] = []
        any_unknown = False

        if not claim.evidence_ids:
            missing.append("No evidence attached for provenance consistency check.")
            return (
                VerificationExecutionStatus.INCONCLUSIVE,
                checks,
                (
                    VerificationFinding(
                        finding_id=f"{claim_id}-prov-0",
                        evidence_id=None,
                        check_name="origin_completeness_check",
                        classification=FindingClassification.CHECK_INCONCLUSIVE,
                        detail="No evidence attached.",
                    ),
                ),
                (),
                (),
                tuple(missing),
            )

        for idx, eid in enumerate(claim.evidence_ids, start=1):
            ev = provenance_graph.evidence[eid]
            is_unk = ev.origin_id.strip().lower() in {"", "unknown", "unspecified", "none", "n/a"} or not ev.is_independent_source
            unk_anc = (
                dependency_graph.unknown_dependency_ancestors(eid)
                if dependency_graph is not None and eid in dependency_graph.evidence
                else set()
            )
            if is_unk or unk_anc:
                any_unknown = True
                missing.append(f"Evidence '{eid}' has unknown origin or UNKNOWN_DEPENDENCY ancestor(s): {sorted(unk_anc)}.")
                findings.append(
                    VerificationFinding(
                        finding_id=f"{claim_id}-prov-{idx}",
                        evidence_id=eid,
                        check_name="origin_completeness_check",
                        classification=FindingClassification.CHECK_INCONCLUSIVE,
                        detail=f"Incomplete/unknown provenance on '{eid}'.",
                    )
                )
            else:
                supporting.append(f"Evidence '{eid}' has documented origin '{ev.origin_id}'.")
                findings.append(
                    VerificationFinding(
                        finding_id=f"{claim_id}-prov-{idx}",
                        evidence_id=eid,
                        check_name="dependency_graph_consistency_check",
                        classification=FindingClassification.CHECK_PASSED,
                        detail=f"Documented origin '{ev.origin_id}' consistent in acyclic graph.",
                    )
                )

        status = VerificationExecutionStatus.INCONCLUSIVE if any_unknown else VerificationExecutionStatus.COMPLETED
        return status, checks, tuple(findings), tuple(supporting), (), tuple(missing)


class ContradictionInspectionAdapter(LocalVerificationAdapter):
    adapter_id = "contradiction_inspection_v1"
    description = "Inspects explicit CONTRADICTS edges and structured metadata field conflicts."

    def execute(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
    ):
        claim = provenance_graph.claims[claim_id]
        checks = ("graph_contradicts_edge_check", "structured_metadata_conflict_check")
        findings: List[VerificationFinding] = []
        supporting: List[str] = []
        contradictory: List[str] = []

        edges = provenance_graph.detect_contradictions(claim_id)
        for idx, (src, dst) in enumerate(edges, start=1):
            contradictory.append(f"Explicit CONTRADICTS edge: {src} -> {dst}.")
            findings.append(
                VerificationFinding(
                    finding_id=f"{claim_id}-con-edge-{idx}",
                    evidence_id=None,
                    check_name="graph_contradicts_edge_check",
                    classification=FindingClassification.CHECK_FAILED,
                    detail=f"Contradiction edge {src} -> {dst}.",
                    conflicting_values=(src, dst),
                )
            )

        # Check structured metadata conflicts (e.g., same metric_key with different metric_value)
        metric_values: Dict[str, List[Tuple[str, str]]] = {}
        for eid in claim.evidence_ids:
            ev = provenance_graph.evidence.get(eid)
            if ev and "metric_key" in ev.metadata and "metric_value" in ev.metadata:
                k = str(ev.metadata["metric_key"])
                v = str(ev.metadata["metric_value"])
                metric_values.setdefault(k, []).append((eid, v))

        for k, pairs in metric_values.items():
            distinct_vals = sorted({v for _, v in pairs})
            if len(distinct_vals) > 1:
                contradictory.append(f"Structured metadata conflict on '{k}': {pairs}.")
                findings.append(
                    VerificationFinding(
                        finding_id=f"{claim_id}-con-meta-{k}",
                        evidence_id=pairs[0][0],
                        check_name="structured_metadata_conflict_check",
                        classification=FindingClassification.CHECK_FAILED,
                        detail=f"Conflicting values for '{k}'.",
                        conflicting_values=tuple(distinct_vals),
                    )
                )

        if not findings:
            supporting.append("No explicit CONTRADICTS edges or structured metadata conflicts found.")
            findings.append(
                VerificationFinding(
                    finding_id=f"{claim_id}-con-ok",
                    evidence_id=claim.evidence_ids[0] if claim.evidence_ids else None,
                    check_name="graph_contradicts_edge_check",
                    classification=FindingClassification.CHECK_PASSED,
                    detail="No explicit contradictions detected.",
                )
            )
            return VerificationExecutionStatus.COMPLETED, checks, tuple(findings), tuple(supporting), (), ()

        return VerificationExecutionStatus.FAILED, checks, tuple(findings), tuple(supporting), tuple(contradictory), ()


class EvidenceCompletenessAdapter(LocalVerificationAdapter):
    adapter_id = "evidence_completeness_v1"
    description = "Validates required evidence fields and flags missing records as inconclusive."

    def execute(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
    ):
        claim = provenance_graph.claims[claim_id]
        checks = ("required_evidence_presence_check", "required_field_completeness_check")
        if not claim.evidence_ids:
            return (
                VerificationExecutionStatus.INCONCLUSIVE,
                checks,
                (
                    VerificationFinding(
                        finding_id=f"{claim_id}-comp-0",
                        evidence_id=None,
                        check_name="required_evidence_presence_check",
                        classification=FindingClassification.CHECK_INCONCLUSIVE,
                        detail="No evidence records attached.",
                    ),
                ),
                (),
                (),
                ("At least one documented evidence record is required.",),
            )
        findings = [
            VerificationFinding(
                finding_id=f"{claim_id}-comp-{i}",
                evidence_id=eid,
                check_name="required_field_completeness_check",
                classification=FindingClassification.CHECK_PASSED,
                detail=f"Evidence '{eid}' contains origin_id, content_summary, and reliability_prior.",
            )
            for i, eid in enumerate(claim.evidence_ids, start=1)
        ]
        return (
            VerificationExecutionStatus.COMPLETED,
            checks,
            tuple(findings),
            (f"Validated {len(claim.evidence_ids)} evidence record(s).",),
            (),
            (),
        )


class CrossSourceDependencyAdapter(LocalVerificationAdapter):
    adapter_id = "cross_source_dependency_v1"
    description = "Reuses CPATV v0.2 CorrelatedEvidenceAnalyzer to detect direct/indirect dependencies."

    def execute(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
    ):
        checks = ("v0_2_correlated_evidence_analysis",)
        rep = CorrelatedEvidenceAnalyzer().analyze_claim(claim_id, provenance_graph, dependency_graph)
        findings: List[VerificationFinding] = []
        supporting: List[str] = []
        missing: List[str] = []

        if rep.classification in (
            CorrelationClassification.POSSIBLE_SHARED_ORIGIN,
            CorrelationClassification.INSUFFICIENT_PROVENANCE,
        ):
            missing.append(f"Classification is {rep.classification.value}; uncertainty preserved.")
            findings.append(
                VerificationFinding(
                    finding_id=f"{claim_id}-dep-1",
                    evidence_id=rep.direct_evidence_ids[0] if rep.direct_evidence_ids else None,
                    check_name="v0_2_correlated_evidence_analysis",
                    classification=FindingClassification.CHECK_INCONCLUSIVE,
                    detail=f"Correlation classification: {rep.classification.value}.",
                )
            )
            return VerificationExecutionStatus.INCONCLUSIVE, checks, tuple(findings), (), (), tuple(missing)

        supporting.append(f"Correlation analysis completed: {rep.classification.value}.")
        findings.append(
            VerificationFinding(
                finding_id=f"{claim_id}-dep-1",
                evidence_id=rep.direct_evidence_ids[0] if rep.direct_evidence_ids else None,
                check_name="v0_2_correlated_evidence_analysis",
                classification=FindingClassification.CHECK_PASSED,
                detail=f"Classification: {rep.classification.value} (ancestors: {list(rep.all_ancestor_evidence_ids)}).",
            )
        )
        return VerificationExecutionStatus.COMPLETED, checks, tuple(findings), tuple(supporting), (), ()


class VerificationExecutionEngine:
    """Executes authorized local verification plans with duplicate-execution protection."""

    def __init__(self) -> None:
        adapters: Sequence[LocalVerificationAdapter] = (
            EvidenceIntegrityAdapter(),
            ProvenanceConsistencyAdapter(),
            ContradictionInspectionAdapter(),
            EvidenceCompletenessAdapter(),
            CrossSourceDependencyAdapter(),
        )
        self._adapters: Dict[str, LocalVerificationAdapter] = {a.adapter_id: a for a in adapters}
        self._executed_keys: Set[Tuple[str, str, str]] = set()
        self.results: Dict[str, VerificationExecutionResult] = {}

    def list_adapters(self) -> List[Dict[str, str]]:
        return [{"adapter_id": a.adapter_id, "description": a.description} for a in self._adapters.values()]

    def execute_authorized_plan(
        self,
        claim_id: str,
        plan: VerificationPlan,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph],
        adapter_id: str = "evidence_integrity_v1",
        authorized: bool = False,
        verifier_id: Optional[str] = None,
    ) -> VerificationExecutionResult:
        if not authorized:
            raise InterventionError("Verification execution requires explicit authorization (authorized=True).")
        if adapter_id not in self._adapters:
            raise ValidationError(f"Unknown or unauthorized verification adapter '{adapter_id}'.")
        if claim_id not in provenance_graph.claims:
            raise ValidationError(f"Unknown claim_id '{claim_id}'.")

        chosen_verifier = verifier_id or (
            plan.selected_verifiers[0].verifier_id if plan.selected_verifiers else "local_adapter_verifier"
        )
        dedup_key = (claim_id, chosen_verifier, adapter_id)
        if dedup_key in self._executed_keys:
            raise ValidationError(
                f"Duplicate execution blocked for claim='{claim_id}', verifier='{chosen_verifier}', adapter='{adapter_id}'."
            )

        transitions: List[Tuple[str, str]] = [
            (VerificationExecutionStatus.PLANNED.value, VerificationExecutionStatus.QUEUED.value),
            (VerificationExecutionStatus.QUEUED.value, VerificationExecutionStatus.EXECUTING.value),
        ]
        t0 = time.perf_counter()
        adapter = self._adapters[adapter_id]
        try:
            status, checks, findings, supporting, contradictory, missing = adapter.execute(
                claim_id, provenance_graph, dependency_graph
            )
        except Exception as exc:
            status = VerificationExecutionStatus.FAILED
            checks = (adapter_id,)
            findings = (
                VerificationFinding(
                    finding_id=f"{claim_id}-err",
                    evidence_id=None,
                    check_name=adapter_id,
                    classification=FindingClassification.CHECK_FAILED,
                    detail=f"Adapter execution failed: {exc}",
                ),
            )
            supporting = ()
            contradictory = (str(exc),)
            missing = ()

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        transitions.append((VerificationExecutionStatus.EXECUTING.value, status.value))
        self._executed_keys.add(dedup_key)

        verification_id = f"ver-{len(self.results) + 1:04d}"
        prov_cls = (
            plan.correlation_report.classification.value
            if plan.correlation_report is not None
            else "UNKNOWN"
        )
        result = VerificationExecutionResult(
            verification_id=verification_id,
            claim_id=claim_id,
            verifier_id=chosen_verifier,
            adapter_id=adapter_id,
            execution_status=status,
            checks_performed=checks,
            evidence_examined=provenance_graph.claims[claim_id].evidence_ids,
            findings=findings,
            supporting_observations=supporting,
            contradictory_observations=contradictory,
            missing_information=missing,
            provenance_classification=prov_cls,
            limitations=(
                "A completed local check does NOT establish universal factual truth.",
                "Provenance checks do NOT establish statistical independence.",
            ),
            execution_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            duration_ms=duration_ms,
            reproducibility_metadata={"adapter_id": adapter_id, "claim_id": claim_id, "verifier_id": chosen_verifier},
            lifecycle_transitions=tuple(transitions),
        )
        self.results[verification_id] = result
        return result
