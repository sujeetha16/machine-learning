"""Comprehensive test suite for CPATV v0.2 Correlated Evidence Intelligence."""

from __future__ import annotations

import pytest

from cpatv import (
    ClaimRecord,
    CorrelatedEvidenceAnalyzer,
    CorrelationClassification,
    DependencyRelationType,
    EdgeType,
    EvidenceDependencyEdge,
    EvidenceDependencyGraph,
    EvidenceRecord,
    InterventionAction,
    PropagationAwareVerificationAllocator,
    ProvenanceEdge,
    ProvenanceError,
    ProvenanceGraph,
    ValidationError,
    VerifierProfile,
    VerifierProvenanceStatus,
)


def test_1_two_evidence_items_sharing_direct_source() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_root = EvidenceRecord("e_root", "reuters_wire", "Primary wire report", 0.85)
    e_a = EvidenceRecord("e_a", "agent_a_feed", "Agent A citation", 0.80)
    e_b = EvidenceRecord("e_b", "agent_b_feed", "Agent B citation", 0.80)
    for ev in (e_root, e_a, e_b):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    dg.add_dependency(
        EvidenceDependencyEdge("e_root", "e_a", DependencyRelationType.DIRECTLY_DERIVED_FROM, "citation_a", "t1")
    )
    dg.add_dependency(
        EvidenceDependencyEdge("e_root", "e_b", DependencyRelationType.DIRECTLY_DERIVED_FROM, "citation_b", "t2")
    )

    c = ClaimRecord("c1", "agent_a", "Market moved 2%", 0.6, evidence_ids=("e_a", "e_b"))
    pg.add_claim(c)

    report = CorrelatedEvidenceAnalyzer().analyze_claim("c1", pg, dg)
    assert report.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert "e_root" in report.all_ancestor_evidence_ids
    assert any(w.warning_code == "SHARED_DEPENDENCY_ANCESTOR" for w in report.warnings)


def test_2_two_evidence_items_sharing_indirect_source() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_x = EvidenceRecord("e_x", "source_x", "Original study X", 0.9)
    e_y = EvidenceRecord("e_y", "source_y", "Blog Y reproducing X", 0.7)
    e_a = EvidenceRecord("e_a", "agent_a", "Agent A summary of X", 0.75)
    e_b = EvidenceRecord("e_b", "agent_b", "Agent B summary of Y", 0.70)
    for ev in (e_x, e_y, e_a, e_b):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    dg.add_dependency(EvidenceDependencyEdge("e_x", "e_y", DependencyRelationType.REPRODUCED_FROM, "mirror_log"))
    dg.add_dependency(EvidenceDependencyEdge("e_x", "e_a", DependencyRelationType.SUMMARIZED_FROM, "a_log"))
    dg.add_dependency(EvidenceDependencyEdge("e_y", "e_b", DependencyRelationType.SUMMARIZED_FROM, "b_log"))

    pg.add_claim(ClaimRecord("c_ind", "agent_c", "Claim from A and B", 0.65, evidence_ids=("e_a", "e_b")))

    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_ind", pg, dg)
    assert report.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert "e_x" in dg.common_ancestors("e_a", "e_b")
    assert len(report.dependency_paths) >= 2


def test_3_different_urls_derived_from_same_source() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_orig = EvidenceRecord("e_orig", "sec_edgar_10k", "SEC 10-K filing", 0.95, metadata={"url": "https://sec.gov/1"})
    e_url1 = EvidenceRecord("e_url1", "mirror_news_1", "News mirror 1", 0.75, metadata={"url": "https://news1.example/a"})
    e_url2 = EvidenceRecord("e_url2", "mirror_news_2", "News mirror 2", 0.75, metadata={"url": "https://news2.example/b"})
    for ev in (e_orig, e_url1, e_url2):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    dg.add_dependency(EvidenceDependencyEdge("e_orig", "e_url1", DependencyRelationType.REPRODUCED_FROM, "reprint_1"))
    dg.add_dependency(EvidenceDependencyEdge("e_orig", "e_url2", DependencyRelationType.REPRODUCED_FROM, "reprint_2"))
    pg.add_claim(ClaimRecord("c_urls", "analyst", "Revenue grew 10%", 0.7, evidence_ids=("e_url1", "e_url2")))

    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_urls", pg, dg)
    assert report.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert "e_orig" in dg.common_ancestors("e_url1", "e_url2")


def test_4_agent_inheriting_another_agents_claim() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_src = EvidenceRecord("e_src", "pubmed_1", "Trial abstract", 0.88)
    pg.add_evidence(e_src)
    dg.add_evidence(e_src)

    c1 = ClaimRecord("c_agent_a", "agent_a", "Drug reduces biomarker", 0.7, evidence_ids=("e_src",))
    c2 = ClaimRecord("c_agent_c", "agent_c", "Agent C inherits Agent A", 0.72)
    pg.add_claim(c1)
    pg.add_claim(c2)
    pg.add_edge(ProvenanceEdge("c_agent_a", "c_agent_c", EdgeType.INHERITED_FROM))

    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_agent_c", pg, dg)
    assert report.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert "c_agent_a" in report.shared_origin_claims
    assert "pubmed_1" in report.origin_families


def test_5_two_evidence_items_with_no_recorded_common_ancestor() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e1 = EvidenceRecord("e1", "pubmed_api", "Study 1", 0.85)
    e2 = EvidenceRecord("e2", "fda_registry", "Registry 2", 0.90)
    for ev in (e1, e2):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    pg.add_claim(ClaimRecord("c_sep", "agent_a", "Supported by 2 distinct sources", 0.75, evidence_ids=("e1", "e2")))
    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_sep", pg, dg)
    assert report.classification == CorrelationClassification.NO_SHARED_ORIGIN_OBSERVED
    assert "no_shared_origin_observed_not_proof_of_statistical_independence" in report.reasons


def test_6_missing_provenance() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    pg.add_claim(ClaimRecord("c_empty", "agent_a", "Unbacked claim", 0.6, evidence_ids=()))

    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_empty", pg, dg)
    assert report.classification == CorrelationClassification.INSUFFICIENT_PROVENANCE
    assert any(w.warning_code == "MISSING_EVIDENCE" for w in report.warnings)


def test_7_cyclic_dependency_attempts_rejected() -> None:
    dg = EvidenceDependencyGraph()
    e1 = EvidenceRecord("e1", "org1", "E1", 0.8)
    e2 = EvidenceRecord("e2", "org2", "E2", 0.8)
    dg.add_evidence(e1)
    dg.add_evidence(e2)
    dg.add_dependency(EvidenceDependencyEdge("e1", "e2", DependencyRelationType.DIRECTLY_DERIVED_FROM, "rec1"))

    with pytest.raises(ProvenanceError):
        dg.add_dependency(EvidenceDependencyEdge("e2", "e1", DependencyRelationType.DIRECTLY_DERIVED_FROM, "rec2"))

    with pytest.raises(ProvenanceError):
        EvidenceDependencyEdge("e1", "e1", DependencyRelationType.INHERITED_FROM, "self")


def test_8_invalid_dependency_references_and_unjustified_independence_rejected() -> None:
    dg = EvidenceDependencyGraph()
    dg.add_evidence(EvidenceRecord("e1", "org1", "E1", 0.8))

    with pytest.raises(ProvenanceError):
        dg.add_dependency(EvidenceDependencyEdge("missing_src", "e1", DependencyRelationType.REPRODUCED_FROM, "r"))

    with pytest.raises(ProvenanceError):
        dg.add_dependency(EvidenceDependencyEdge("e1", "missing_dst", DependencyRelationType.REPRODUCED_FROM, "r"))

    with pytest.raises(ValidationError):
        EvidenceDependencyEdge("e1", "e2", DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM, provenance_record="   ")


def test_9_mixed_independent_and_dependent_evidence() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_x = EvidenceRecord("e_x", "src_x", "Root X", 0.85)
    e_a = EvidenceRecord("e_a", "feed_a", "Derived A", 0.80)
    e_z = EvidenceRecord("e_z", "src_z", "Separate Z", 0.88)
    for ev in (e_x, e_a, e_z):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    dg.add_dependency(EvidenceDependencyEdge("e_x", "e_a", DependencyRelationType.SUMMARIZED_FROM, "sum_a"))
    dg.add_dependency(EvidenceDependencyEdge("e_x", "e_z", DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM, "audit_z"))

    pg.add_claim(ClaimRecord("c_mix", "agent_a", "Mixed support", 0.65, evidence_ids=("e_a", "e_z")))
    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_mix", pg, dg)
    assert report.classification == CorrelationClassification.NO_SHARED_ORIGIN_OBSERVED
    assert dg.common_ancestors("e_a", "e_z") == set()


def test_10_multiple_verifiers_sharing_evidence_origin() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_root = EvidenceRecord("e_root", "shared_wire", "Shared wire", 0.85)
    e_claim = EvidenceRecord("e_claim", "news_a", "Claim copy", 0.80)
    e_ver1 = EvidenceRecord("e_ver1", "news_b", "Verifier 1 copy", 0.80)
    for ev in (e_root, e_claim, e_ver1):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    dg.add_dependency(EvidenceDependencyEdge("e_root", "e_claim", DependencyRelationType.REPRODUCED_FROM, "r1"))
    dg.add_dependency(EvidenceDependencyEdge("e_root", "e_ver1", DependencyRelationType.REPRODUCED_FROM, "r2"))
    pg.add_claim(ClaimRecord("c_v", "agent_a", "Uncertain claim", 0.45, downstream_impact=2.0, evidence_ids=("e_claim",)))

    verifiers = (
        VerifierProfile("v_overlap_indirect", "news_b", 0.90, 0.05, 0.10, evidence_ids=("e_ver1",)),
        VerifierProfile("v_distinct", "independent_lab", 0.88, 0.06, 0.15),
    )
    allocator = PropagationAwareVerificationAllocator(verifiers)
    plan = allocator.allocate("c_v", pg, available_budget=1.0, dependency_graph=dg)

    assert plan.recommended_action == InterventionAction.VERIFY
    assert tuple(v.verifier_id for v in plan.selected_verifiers) == ("v_distinct",)
    eval_map = {ev.verifier_id: ev for ev in plan.verifier_evaluations}
    assert eval_map["v_overlap_indirect"].status == VerifierProvenanceStatus.PROVENANCE_OVERLAPPING
    assert eval_map["v_distinct"].status == VerifierProvenanceStatus.PROVENANCE_DISTINCT


def test_11_verifier_with_unknown_provenance_excluded_conservatively() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_claim = EvidenceRecord("e_claim", "pubmed_api", "Trial A", 0.85)
    e_unk = EvidenceRecord("e_unk", "unknown", "Unknown origin", 0.50)
    for ev in (e_claim, e_unk):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    dg.add_dependency(EvidenceDependencyEdge("e_unk", "e_claim", DependencyRelationType.UNKNOWN_DEPENDENCY, "unverified"))
    pg.add_claim(ClaimRecord("c_unk", "agent_a", "Uncertain claim", 0.50, downstream_impact=1.0, evidence_ids=("e_claim",)))

    verifiers = (
        VerifierProfile("v_unk_flag", "some_api", 0.90, 0.05, 0.10, provenance_known=False),
        VerifierProfile("v_unk_origin", "unknown", 0.90, 0.05, 0.10),
    )
    allocator = PropagationAwareVerificationAllocator(verifiers)
    plan = allocator.allocate("c_unk", pg, available_budget=1.0, dependency_graph=dg)

    assert plan.selected_verifiers == ()
    assert plan.insufficient_independence is True
    assert plan.recommended_action == InterventionAction.REQUEST_EVIDENCE
    assert all(ev.status == VerifierProvenanceStatus.PROVENANCE_UNKNOWN for ev in plan.verifier_evaluations)


def test_12_contradictory_claims_supported_by_overlapping_evidence() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e_shared = EvidenceRecord("e_shared", "shared_dataset", "Ambiguous table", 0.70)
    pg.add_evidence(e_shared)
    dg.add_evidence(e_shared)

    c1 = ClaimRecord("c1", "agent_a", "Metric increased", 0.60, evidence_ids=("e_shared",))
    c2 = ClaimRecord("c2", "agent_b", "Metric decreased", 0.60, evidence_ids=("e_shared",))
    pg.add_claim(c1)
    pg.add_claim(c2)
    pg.add_edge(ProvenanceEdge("c2", "c1", EdgeType.CONTRADICTS))

    verifiers = (VerifierProfile("v_same", "shared_dataset", 0.90, 0.05, 0.10),)
    allocator = PropagationAwareVerificationAllocator(verifiers)
    plan = allocator.allocate("c1", pg, available_budget=1.0, dependency_graph=dg)

    assert plan.recommended_action == InterventionAction.ABSTAIN
    assert plan.insufficient_independence is True
    assert plan.correlation_report is not None
    assert plan.correlation_report.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN


def test_13_repeated_evidence_submitted_under_different_identifiers() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e1 = EvidenceRecord("e_id_1", "origin_1", "  Quarterly revenue rose 12% YoY  ", 0.8)
    e2 = EvidenceRecord("e_id_2", "origin_2", "quarterly revenue rose 12% yoy", 0.8)
    for ev in (e1, e2):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    pg.add_claim(ClaimRecord("c_rep", "agent_a", "Revenue up 12%", 0.7, evidence_ids=("e_id_1", "e_id_2")))
    report = CorrelatedEvidenceAnalyzer().analyze_claim("c_rep", pg, dg)

    assert report.classification == CorrelationClassification.CONFIRMED_SHARED_ORIGIN
    assert any(w.warning_code == "REPEATED_EVIDENCE_CONTENT" for w in report.warnings)


def test_14_disconnected_evidence_graphs() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    e1 = EvidenceRecord("e1", "org_alpha", "Alpha report", 0.85)
    e2 = EvidenceRecord("e2", "org_beta", "Beta report", 0.85)
    e_other = EvidenceRecord("e_other", "org_gamma", "Disconnected gamma", 0.85)
    for ev in (e1, e2, e_other):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    pg.add_claim(ClaimRecord("c_a", "agent_a", "Claim A", 0.7, evidence_ids=("e1",)))
    pg.add_claim(ClaimRecord("c_b", "agent_b", "Claim B", 0.7, evidence_ids=("e2",)))

    rep_a = CorrelatedEvidenceAnalyzer().analyze_claim("c_a", pg, dg)
    assert rep_a.classification == CorrelationClassification.NO_SHARED_ORIGIN_OBSERVED
    assert rep_a.shared_origin_claims == {}


def test_15_large_dependency_graph_traversal_deterministic_and_fast() -> None:
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()
    n = 150
    for i in range(n):
        ev = EvidenceRecord(f"e_{i}", f"org_{i}", f"Evidence node {i}", 0.8)
        pg.add_evidence(ev)
        dg.add_evidence(ev)
    for i in range(n - 1):
        dg.add_dependency(
            EvidenceDependencyEdge(f"e_{i}", f"e_{i + 1}", DependencyRelationType.DIRECTLY_DERIVED_FROM, f"step_{i}")
        )
    # Duplicate edge should be idempotently ignored
    dg.add_dependency(
        EvidenceDependencyEdge("e_0", "e_1", DependencyRelationType.DIRECTLY_DERIVED_FROM, "step_0")
    )

    pg.add_claim(ClaimRecord("c_deep", "agent_a", "Deep chain claim", 0.65, evidence_ids=(f"e_{n - 1}",)))
    anc = dg.confirmed_ancestors(f"e_{n - 1}")
    assert len(anc) == n
    report1 = CorrelatedEvidenceAnalyzer().analyze_claim("c_deep", pg, dg)
    report2 = CorrelatedEvidenceAnalyzer().analyze_claim("c_deep", pg, dg)
    assert report1 == report2
    assert len(report1.all_ancestor_evidence_ids) == n
