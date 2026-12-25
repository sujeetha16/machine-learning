"""Propagation-Aware Independent Verification Allocation (CPATV v0.1 + v0.2)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple

from claim_level_mode_a_multi_action.bayesian_verification import compute_likelihood_ratio, propagate_posterior
from claim_level_mode_a_multi_action.types import VerificationOutcome

from .correlated_evidence import (
    CorrelatedEvidenceAnalyzer,
    CorrelatedEvidenceReport,
    CorrelationClassification,
)
from .dependency_model import EvidenceDependencyGraph
from .errors import ValidationError
from .models import InterventionAction, VerifierProfile
from .provenance import ProvenanceGraph


class VerifierProvenanceStatus(str, Enum):
    """Conservative provenance classification for a candidate verifier."""

    PROVENANCE_DISTINCT = "PROVENANCE_DISTINCT"
    PROVENANCE_OVERLAPPING = "PROVENANCE_OVERLAPPING"
    PROVENANCE_UNKNOWN = "PROVENANCE_UNKNOWN"


@dataclass(frozen=True)
class VerifierEvaluation:
    """Explainable provenance and selection evaluation for a single verifier."""

    verifier_id: str
    origin_family: str
    status: VerifierProvenanceStatus
    selected: bool
    reason: str
    overlapping_origins: Tuple[str, ...] = ()
    overlapping_ancestors: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationPlan:
    """Output of propagation-aware independent verification allocation."""

    claim_id: str
    selected_verifiers: Tuple[VerifierProfile, ...]
    total_cost: float
    effective_independent_origins: int
    recommended_action: InterventionAction
    reason: str
    correlation_report: Optional[CorrelatedEvidenceReport] = None
    verifier_evaluations: Tuple[VerifierEvaluation, ...] = ()
    insufficient_independence: bool = False


_UNKNOWN_ORIGINS = frozenset({"", "unknown", "unspecified", "none", "n/a"})


class PropagationAwareVerificationAllocator:
    """Selects minimum-cost provenance-distinct verifiers considering direct/indirect dependencies & impact."""

    def __init__(self, verifiers: Sequence[VerifierProfile]) -> None:
        seen: Set[str] = set()
        for v in verifiers:
            if v.verifier_id in seen:
                raise ValidationError(f"Duplicate verifier_id '{v.verifier_id}'.")
            seen.add(v.verifier_id)
        self._verifiers: Tuple[VerifierProfile, ...] = tuple(verifiers)
        self._analyzer = CorrelatedEvidenceAnalyzer()

    def allocate(
        self,
        claim_id: str,
        graph: ProvenanceGraph,
        available_budget: float,
        min_independent_verifiers: int = 1,
        omega_eff: float = 0.65,
        dependency_graph: Optional[EvidenceDependencyGraph] = None,
    ) -> VerificationPlan:
        if available_budget < 0.0:
            raise ValidationError(f"available_budget must be non-negative, got {available_budget}.")

        claim = graph.claims[claim_id]
        corr_report = self._analyzer.analyze_claim(
            claim_id=claim_id,
            provenance_graph=graph,
            dependency_graph=dependency_graph,
        )
        claim_origins = set(corr_report.origin_families)
        claim_ancestors = set(corr_report.all_ancestor_evidence_ids)
        contradictions = graph.detect_contradictions(claim_id)
        downstream_count = len(graph.trace_downstream(claim_id))
        risk = 1.0 - claim.prior_belief

        # Evaluate every verifier's provenance (distinct, overlapping, or unknown)
        distinct_pool: List[VerifierProfile] = []
        pre_evaluations: Dict[str, VerifierEvaluation] = {}
        verifier_ancestors_map: Dict[str, Set[str]] = {}

        for v in self._verifiers:
            v_origin_norm = v.origin_family.strip().lower()
            if not v.provenance_known or v_origin_norm in _UNKNOWN_ORIGINS:
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_UNKNOWN,
                    selected=False,
                    reason="excluded_unknown_verifier_provenance",
                )
                continue

            v_origins: Set[str] = {v.origin_family}
            v_ancestors: Set[str] = set()
            unknown_v_ev = False
            for ev_id in v.evidence_ids:
                if dependency_graph is not None and ev_id in dependency_graph.evidence:
                    anc = dependency_graph.confirmed_ancestors(ev_id, include_self=True)
                    v_ancestors.update(anc)
                    for a in anc:
                        a_origin = dependency_graph.evidence[a].origin_id
                        if a_origin.strip().lower() in _UNKNOWN_ORIGINS:
                            unknown_v_ev = True
                        else:
                            v_origins.add(a_origin)
                elif ev_id in graph.evidence:
                    v_ancestors.add(ev_id)
                    ev_origin = graph.evidence[ev_id].origin_id
                    if ev_origin.strip().lower() in _UNKNOWN_ORIGINS:
                        unknown_v_ev = True
                    else:
                        v_origins.add(ev_origin)
                else:
                    unknown_v_ev = True

            if unknown_v_ev:
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_UNKNOWN,
                    selected=False,
                    reason="excluded_verifier_references_unknown_evidence",
                )
                continue

            overlapping_origins = sorted(v_origins.intersection(claim_origins))
            overlapping_ancestors = sorted(v_ancestors.intersection(claim_ancestors))
            if overlapping_origins or overlapping_ancestors:
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_OVERLAPPING,
                    selected=False,
                    reason="excluded_shared_direct_or_indirect_origin",
                    overlapping_origins=tuple(overlapping_origins),
                    overlapping_ancestors=tuple(overlapping_ancestors),
                )
                continue

            verifier_ancestors_map[v.verifier_id] = v_ancestors
            distinct_pool.append(v)

        # Score each provenance-distinct verifier by expected VOI per unit cost, scaled by impact
        impact_weight = claim.downstream_impact * (1.0 + 0.25 * float(downstream_count))
        scored: List[Tuple[float, VerifierProfile]] = []
        for v in distinct_pool:
            lr_pass = compute_likelihood_ratio(VerificationOutcome.PASS, v.sensitivity, v.fpr)
            lr_fail = compute_likelihood_ratio(VerificationOutcome.FAIL, v.sensitivity, v.fpr)
            b_pass = propagate_posterior(claim.prior_belief, lr_pass) or claim.prior_belief
            b_fail = propagate_posterior(claim.prior_belief, lr_fail) or claim.prior_belief
            p_pass = claim.prior_belief * v.sensitivity + (1.0 - claim.prior_belief) * v.fpr
            l_no_ver = min(risk, omega_eff)
            l_s2 = p_pass * min(1.0 - b_pass, omega_eff) + (1.0 - p_pass) * min(1.0 - b_fail, omega_eff)
            net_voi = (l_no_ver - l_s2) * impact_weight - v.cost
            if net_voi > 1e-12 or contradictions:
                eff_ratio = net_voi / max(v.cost, 1e-6)
                scored.append((eff_ratio, v))
            else:
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_DISTINCT,
                    selected=False,
                    reason="provenance_distinct_but_non_positive_net_voi",
                )

        scored.sort(key=lambda item: (-item[0], item[1].cost, item[1].verifier_id))

        selected: List[VerifierProfile] = []
        used_families: Set[str] = set(claim_origins)
        used_ancestors: Set[str] = set(claim_ancestors)
        spent = 0.0
        for _, v in scored:
            v_ancestors = verifier_ancestors_map.get(v.verifier_id, set())
            if v.origin_family in used_families or v_ancestors.intersection(used_ancestors):
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_OVERLAPPING,
                    selected=False,
                    reason="excluded_overlaps_already_selected_verifier_origin",
                    overlapping_origins=(v.origin_family,) if v.origin_family in used_families else (),
                    overlapping_ancestors=tuple(sorted(v_ancestors.intersection(used_ancestors))),
                )
                continue
            if spent + v.cost <= available_budget + 1e-12 and (
                len(selected) < min_independent_verifiers or contradictions
            ):
                selected.append(v)
                used_families.add(v.origin_family)
                used_ancestors.update(v_ancestors)
                spent += v.cost
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_DISTINCT,
                    selected=True,
                    reason="selected_provenance_distinct_positive_voi",
                )
            else:
                pre_evaluations[v.verifier_id] = VerifierEvaluation(
                    verifier_id=v.verifier_id,
                    origin_family=v.origin_family,
                    status=VerifierProvenanceStatus.PROVENANCE_DISTINCT,
                    selected=False,
                    reason="provenance_distinct_skipped_budget_or_quota",
                )

        ordered_evaluations = tuple(pre_evaluations[v.verifier_id] for v in self._verifiers)

        if not claim_origins and not selected:
            return VerificationPlan(
                claim_id=claim_id,
                selected_verifiers=(),
                total_cost=0.0,
                effective_independent_origins=0,
                recommended_action=InterventionAction.REQUEST_EVIDENCE,
                reason="missing_evidence_and_no_independent_verifier",
                correlation_report=corr_report,
                verifier_evaluations=ordered_evaluations,
                insufficient_independence=True,
            )

        if contradictions and not selected:
            return VerificationPlan(
                claim_id=claim_id,
                selected_verifiers=(),
                total_cost=0.0,
                effective_independent_origins=len(claim_origins),
                recommended_action=InterventionAction.ABSTAIN,
                reason="contradictory_evidence_without_independent_verifier_budget",
                correlation_report=corr_report,
                verifier_evaluations=ordered_evaluations,
                insufficient_independence=True,
            )

        if selected:
            return VerificationPlan(
                claim_id=claim_id,
                selected_verifiers=tuple(selected),
                total_cost=spent,
                effective_independent_origins=len(used_families),
                recommended_action=InterventionAction.VERIFY,
                reason="independent_verifier_allocated",
                correlation_report=corr_report,
                verifier_evaluations=ordered_evaluations,
                insufficient_independence=False,
            )

        insufficient = (
            corr_report.classification
            in (
                CorrelationClassification.INSUFFICIENT_PROVENANCE,
                CorrelationClassification.POSSIBLE_SHARED_ORIGIN,
            )
            and not distinct_pool
        )

        if risk > omega_eff:
            return VerificationPlan(
                claim_id=claim_id,
                selected_verifiers=(),
                total_cost=0.0,
                effective_independent_origins=len(claim_origins),
                recommended_action=InterventionAction.BLOCK,
                reason="risk_above_blocking_threshold_without_positive_voi",
                correlation_report=corr_report,
                verifier_evaluations=ordered_evaluations,
                insufficient_independence=insufficient,
            )

        if insufficient:
            return VerificationPlan(
                claim_id=claim_id,
                selected_verifiers=(),
                total_cost=0.0,
                effective_independent_origins=len(claim_origins),
                recommended_action=InterventionAction.REQUEST_EVIDENCE,
                reason="insufficient_provenance_independence_for_verifier_allocation",
                correlation_report=corr_report,
                verifier_evaluations=ordered_evaluations,
                insufficient_independence=True,
            )

        return VerificationPlan(
            claim_id=claim_id,
            selected_verifiers=(),
            total_cost=0.0,
            effective_independent_origins=len(claim_origins),
            recommended_action=InterventionAction.ALLOW,
            reason="low_risk_sufficient_provenance",
            correlation_report=corr_report,
            verifier_evaluations=ordered_evaluations,
            insufficient_independence=False,
        )
