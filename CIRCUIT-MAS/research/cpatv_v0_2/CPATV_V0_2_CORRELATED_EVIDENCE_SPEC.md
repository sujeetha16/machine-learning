# CPATV v0.2 — Correlated Evidence Specification

**Project:** CIRCUIT-MAS (Causal Information-Flow Risk Control for Multi-Agent AI Systems)  
**Subsystem:** CPATV v0.2 — Correlated Evidence Intelligence  
**Status:** Implemented & Unit-Tested

---

## 1. Objective

CPATV v0.2 extends CPATV v0.1 to distinguish genuinely provenance-distinct evidence from apparently separate claims that share direct or indirect information dependencies (e.g., mirrored URLs, agent summaries of another agent's source, inherited claims, or repeated content under different identifiers).

Core principle:
- **Evidence dependence != claim falsity**: Shared provenance lowers effective independent support and triggers correlated-support warnings; it does not prove a claim is false.
- **No shared origin observed != statistical independence**: `NO_SHARED_ORIGIN_OBSERVED` means only that the recorded provenance graph did not reveal a shared ancestor.

---

## 2. Explicit Dependency Relationships (`cpatv/dependency_model.py`)

`DependencyRelationType` defines six explicit evidence-to-evidence dependency types:
1. `DIRECTLY_DERIVED_FROM`
2. `REPRODUCED_FROM`
3. `SUMMARIZED_FROM`
4. `INHERITED_FROM`
5. `INDEPENDENTLY_OBTAINED_FROM` (requires a non-empty `provenance_record`; never assumed by default)
6. `UNKNOWN_DEPENDENCY` (treated conservatively as `POSSIBLE_SHARED_ORIGIN`, never as independent)

Each `EvidenceDependencyEdge` records `source_evidence_id`, `target_evidence_id`, `relation_type`, `provenance_record`, optional `timestamp_or_event_id`, and optional `uncertainty_note`.

---

## 3. Correlated Evidence Analysis Engine (`cpatv/correlated_evidence.py`)

`CorrelatedEvidenceAnalyzer.analyze_claim(claim_id, provenance_graph, dependency_graph)` produces a deterministic `CorrelatedEvidenceReport` classifying each claim into:
- `CONFIRMED_SHARED_ORIGIN`: Confirmed common ancestor $C(e_i, e_j) \neq \emptyset$, shared `origin_id`, repeated normalized `content_summary`, or cross-claim shared origin (including inherited claims).
- `POSSIBLE_SHARED_ORIGIN`: `UNKNOWN_DEPENDENCY` edges or incomplete origin metadata alongside partial provenance.
- `NO_SHARED_ORIGIN_OBSERVED`: Documented provenance with no shared ancestors observed in the graph (explicitly annotated as not proving statistical independence).
- `INSUFFICIENT_PROVENANCE`: Missing evidence or exclusively unknown origin metadata.

---

## 4. Verification Allocator Integration (`cpatv/verification.py`)

`PropagationAwareVerificationAllocator.allocate(..., dependency_graph=None)` evaluates every candidate verifier into `VerifierEvaluation` with status:
- `PROVENANCE_DISTINCT`
- `PROVENANCE_OVERLAPPING` (shares direct or indirect origin/ancestor with claim evidence or an already selected verifier)
- `PROVENANCE_UNKNOWN` (`provenance_known=False`, unknown `origin_family`, or unknown referenced `evidence_ids`)

Only `PROVENANCE_DISTINCT` verifiers are eligible for impact-weighted VOI selection. When provenance independence is insufficient, `VerificationPlan.insufficient_independence` is `True` and `REQUEST_EVIDENCE` or `ABSTAIN` is returned.
