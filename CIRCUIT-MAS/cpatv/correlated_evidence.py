"""Correlated Evidence Analysis Engine for CPATV v0.2."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .dependency_model import EvidenceDependencyGraph
from .errors import ProvenanceError
from .provenance import ProvenanceGraph


class CorrelationClassification(str, Enum):
    """Conservative provenance correlation classification (never proves factual truth or statistical independence)."""

    CONFIRMED_SHARED_ORIGIN = "CONFIRMED_SHARED_ORIGIN"
    POSSIBLE_SHARED_ORIGIN = "POSSIBLE_SHARED_ORIGIN"
    NO_SHARED_ORIGIN_OBSERVED = "NO_SHARED_ORIGIN_OBSERVED"
    INSUFFICIENT_PROVENANCE = "INSUFFICIENT_PROVENANCE"


@dataclass(frozen=True)
class CorrelatedEvidenceWarning:
    """Interpretable warning describing detected or suspected evidence dependence."""

    warning_code: str
    severity: str
    involved_evidence_ids: Tuple[str, ...]
    shared_ancestors: Tuple[str, ...]
    dependency_paths: Tuple[Tuple[str, ...], ...]
    message: str


@dataclass(frozen=True)
class CorrelatedEvidenceReport:
    """Structured correlated-evidence analysis result for a single claim."""

    claim_id: str
    classification: CorrelationClassification
    direct_evidence_ids: Tuple[str, ...]
    direct_origins: Tuple[str, ...]
    all_ancestor_evidence_ids: Tuple[str, ...]
    origin_families: Tuple[str, ...]
    shared_origin_claims: Dict[str, Tuple[str, ...]]
    repeated_or_inherited_evidence: Tuple[Tuple[str, str, str], ...]
    warnings: Tuple[CorrelatedEvidenceWarning, ...]
    dependency_paths: Tuple[Tuple[str, ...], ...]
    reasons: Tuple[str, ...]
    conservative_independent_family_count: int


_UNKNOWN_ORIGINS = frozenset({"", "unknown", "unspecified", "none", "n/a"})


class CorrelatedEvidenceAnalyzer:
    """Analyzes direct and indirect evidence dependencies without conflating dependence with falsity."""

    def analyze_claim(
        self,
        claim_id: str,
        provenance_graph: ProvenanceGraph,
        dependency_graph: Optional[EvidenceDependencyGraph] = None,
    ) -> CorrelatedEvidenceReport:
        if claim_id not in provenance_graph.claims:
            raise ProvenanceError(f"Unknown claim_id '{claim_id}'.")

        claim = provenance_graph.claims[claim_id]
        upstream_nodes = provenance_graph.trace_upstream(claim_id)
        direct_ev_ids = tuple(
            sorted(set(claim.evidence_ids).union(n for n in upstream_nodes if n in provenance_graph.evidence))
        )

        if not direct_ev_ids:
            warning = CorrelatedEvidenceWarning(
                warning_code="MISSING_EVIDENCE",
                severity="HIGH",
                involved_evidence_ids=(),
                shared_ancestors=(),
                dependency_paths=(),
                message="Claim has no documented upstream evidence; independence cannot be assessed.",
            )
            return CorrelatedEvidenceReport(
                claim_id=claim_id,
                classification=CorrelationClassification.INSUFFICIENT_PROVENANCE,
                direct_evidence_ids=(),
                direct_origins=(),
                all_ancestor_evidence_ids=(),
                origin_families=(),
                shared_origin_claims={},
                repeated_or_inherited_evidence=(),
                warnings=(warning,),
                dependency_paths=(),
                reasons=("insufficient_provenance_no_evidence",),
                conservative_independent_family_count=0,
            )

        direct_origins_set: Set[str] = set()
        all_ancestors: Set[str] = set(direct_ev_ids)
        unknown_ancestors: Set[str] = set()
        all_paths: Set[Tuple[str, ...]] = set()
        has_unknown_origin = False

        for ev_id in direct_ev_ids:
            ev = provenance_graph.evidence[ev_id]
            norm_origin = ev.origin_id.strip().lower()
            if norm_origin in _UNKNOWN_ORIGINS:
                has_unknown_origin = True
            else:
                direct_origins_set.add(ev.origin_id)
            if not ev.is_independent_source and (
                dependency_graph is None or ev_id not in dependency_graph.evidence
            ):
                has_unknown_origin = True

            if dependency_graph is not None and ev_id in dependency_graph.evidence:
                anc = dependency_graph.confirmed_ancestors(ev_id, include_self=True)
                all_ancestors.update(anc)
                for a in anc:
                    a_ev = dependency_graph.evidence[a]
                    if a_ev.origin_id.strip().lower() in _UNKNOWN_ORIGINS:
                        has_unknown_origin = True
                    else:
                        direct_origins_set.add(a_ev.origin_id)
                unknown_anc = dependency_graph.unknown_dependency_ancestors(ev_id)
                unknown_ancestors.update(unknown_anc)
                for p in dependency_graph.trace_dependency_paths(ev_id):
                    all_paths.add(p)

        warnings: List[CorrelatedEvidenceWarning] = []
        repeated_or_inherited: List[Tuple[str, str, str]] = []
        reasons: List[str] = []

        # 1. Check pairwise common ancestors among this claim's evidence items
        if dependency_graph is not None:
            for i, e_i in enumerate(direct_ev_ids):
                if e_i not in dependency_graph.evidence:
                    continue
                for e_j in direct_ev_ids[i + 1 :]:
                    if e_j not in dependency_graph.evidence:
                        continue
                    common = sorted(dependency_graph.common_ancestors(e_i, e_j))
                    if common:
                        repeated_or_inherited.append((e_i, e_j, f"common_ancestors:{','.join(common)}"))
                        warnings.append(
                            CorrelatedEvidenceWarning(
                                warning_code="SHARED_DEPENDENCY_ANCESTOR",
                                severity="MEDIUM",
                                involved_evidence_ids=(e_i, e_j),
                                shared_ancestors=tuple(common),
                                dependency_paths=tuple(sorted(all_paths)),
                                message=(
                                    f"Evidence items '{e_i}' and '{e_j}' share documented ancestor(s) "
                                    f"{common}; treat as correlated support."
                                ),
                            )
                        )
                        reasons.append("confirmed_shared_dependency_ancestor")

        # 2. Check repeated evidence under different identifiers (same origin_id or identical content_summary)
        by_origin: Dict[str, List[str]] = defaultdict(list)
        by_summary: Dict[str, List[str]] = defaultdict(list)
        for ev_id in direct_ev_ids:
            ev = provenance_graph.evidence[ev_id]
            if ev.origin_id.strip().lower() not in _UNKNOWN_ORIGINS:
                by_origin[ev.origin_id].append(ev_id)
            norm_summary = " ".join(ev.content_summary.strip().lower().split())
            if norm_summary:
                by_summary[norm_summary].append(ev_id)

        for origin, ev_list in sorted(by_origin.items()):
            if len(ev_list) > 1:
                repeated_or_inherited.append((ev_list[0], ev_list[1], f"shared_origin:{origin}"))
                warnings.append(
                    CorrelatedEvidenceWarning(
                        warning_code="CORRELATED_ORIGIN_FAMILY",
                        severity="MEDIUM",
                        involved_evidence_ids=tuple(ev_list),
                        shared_ancestors=(),
                        dependency_paths=tuple(sorted(all_paths)),
                        message=f"Multiple evidence items {ev_list} share origin_family '{origin}'.",
                    )
                )
                reasons.append("confirmed_shared_origin_family")

        for _, ev_list in sorted(by_summary.items()):
            if len(ev_list) > 1:
                repeated_or_inherited.append((ev_list[0], ev_list[1], "repeated_content_summary"))
                warnings.append(
                    CorrelatedEvidenceWarning(
                        warning_code="REPEATED_EVIDENCE_CONTENT",
                        severity="MEDIUM",
                        involved_evidence_ids=tuple(ev_list),
                        shared_ancestors=(),
                        dependency_paths=tuple(sorted(all_paths)),
                        message=(
                            f"Evidence items {ev_list} carry identical normalized content under different IDs."
                        ),
                    )
                )
                reasons.append("repeated_evidence_different_ids")

        # 3. Check shared origin families with other claims in ProvenanceGraph (including indirect origins)
        shared_claims_raw = provenance_graph.find_shared_origin_claims(claim_id)
        shared_claims: Dict[str, Tuple[str, ...]] = {
            cid: tuple(sorted(origins)) for cid, origins in shared_claims_raw.items()
        }
        if dependency_graph is not None and direct_origins_set:
            for other_id in provenance_graph.claims:
                if other_id == claim_id:
                    continue
                other_origins = set(provenance_graph.get_origin_families(other_id))
                for other_ev in provenance_graph.claims[other_id].evidence_ids:
                    if other_ev in dependency_graph.evidence:
                        for anc in dependency_graph.confirmed_ancestors(other_ev):
                            anc_origin = dependency_graph.evidence[anc].origin_id
                            if anc_origin.strip().lower() not in _UNKNOWN_ORIGINS:
                                other_origins.add(anc_origin)
                overlap = sorted(direct_origins_set.intersection(other_origins))
                if overlap:
                    shared_claims[other_id] = tuple(overlap)

        if shared_claims:
            reasons.append("shared_origin_across_claims")

        # 4. Unknown dependency or unknown origin warnings
        if unknown_ancestors or has_unknown_origin:
            warnings.append(
                CorrelatedEvidenceWarning(
                    warning_code="UNKNOWN_DEPENDENCY_CONSERVATIVE",
                    severity="MEDIUM",
                    involved_evidence_ids=tuple(sorted(unknown_ancestors)) or direct_ev_ids,
                    shared_ancestors=(),
                    dependency_paths=tuple(sorted(all_paths)),
                    message=(
                        "Unknown or incomplete provenance detected; conservatively treated as "
                        "possibly correlated rather than independent."
                    ),
                )
            )
            reasons.append("unknown_dependency_present")

        # 5. Final conservative classification
        has_confirmed_shared = bool(repeated_or_inherited or shared_claims)
        if has_confirmed_shared:
            classification = CorrelationClassification.CONFIRMED_SHARED_ORIGIN
        elif has_unknown_origin and not direct_origins_set:
            classification = CorrelationClassification.INSUFFICIENT_PROVENANCE
        elif unknown_ancestors or has_unknown_origin:
            classification = CorrelationClassification.POSSIBLE_SHARED_ORIGIN
        else:
            classification = CorrelationClassification.NO_SHARED_ORIGIN_OBSERVED
            reasons.append("no_shared_origin_observed_not_proof_of_statistical_independence")

        return CorrelatedEvidenceReport(
            claim_id=claim_id,
            classification=classification,
            direct_evidence_ids=direct_ev_ids,
            direct_origins=tuple(sorted(direct_origins_set)),
            all_ancestor_evidence_ids=tuple(sorted(all_ancestors)),
            origin_families=tuple(sorted(direct_origins_set)),
            shared_origin_claims=shared_claims,
            repeated_or_inherited_evidence=tuple(repeated_or_inherited),
            warnings=tuple(warnings),
            dependency_paths=tuple(sorted(all_paths)),
            reasons=tuple(dict.fromkeys(reasons)),
            conservative_independent_family_count=len(direct_origins_set),
        )
