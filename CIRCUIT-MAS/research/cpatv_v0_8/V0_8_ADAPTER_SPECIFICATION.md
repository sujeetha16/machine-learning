# CIRCUIT-MAS v0.8 — Adapter Specification
1. `evidence_integrity_v1`: Reference existence & SHA-256 `expected_sha256` validation.
2. `provenance_consistency_v1`: Origin completeness & `UNKNOWN_DEPENDENCY` ancestor inspection.
3. `contradiction_inspection_v1`: `CONTRADICTS` edges & structured `metric_key`/`metric_value` conflict detection.
4. `evidence_completeness_v1`: Required evidence presence & field completeness.
5. `cross_source_dependency_v1`: Reuses `CorrelatedEvidenceAnalyzer.analyze_claim(...)` from CPATV v0.2.
