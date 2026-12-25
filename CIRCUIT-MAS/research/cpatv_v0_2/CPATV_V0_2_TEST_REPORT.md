# CPATV v0.2 — Test Report

**Command Executed:**
`C:\Users\ADMIN\AppData\Local\Programs\Python\Python312\python.exe -m pytest tests/test_cpatv_v0_1.py tests/test_cpatv_v0_2.py -v`

**Outcome:** `25 passed in 0.29s` (0 failed, 0 skipped)

---

## 1. Backward Compatibility (CPATV v0.1)
All 10 tests in `tests/test_cpatv_v0_1.py` passed without modification, confirming that `AgentRegistry`, HMAC verification, replay protection, `ProvenanceGraph`, `CPATVController`, `MockAgentAdapter`, and `OptInExternalProviderStub` remain backward-compatible.

---

## 2. CPATV v0.2 Test Coverage (`tests/test_cpatv_v0_2.py`)

| # | Test Case | Status |
|---|---|---|
| 1 | `test_1_two_evidence_items_sharing_direct_source` | PASSED |
| 2 | `test_2_two_evidence_items_sharing_indirect_source` | PASSED |
| 3 | `test_3_different_urls_derived_from_same_source` | PASSED |
| 4 | `test_4_agent_inheriting_another_agents_claim` | PASSED |
| 5 | `test_5_two_evidence_items_with_no_recorded_common_ancestor` | PASSED |
| 6 | `test_6_missing_provenance` | PASSED |
| 7 | `test_7_cyclic_dependency_attempts_rejected` | PASSED |
| 8 | `test_8_invalid_dependency_references_and_unjustified_independence_rejected` | PASSED |
| 9 | `test_9_mixed_independent_and_dependent_evidence` | PASSED |
| 10 | `test_10_multiple_verifiers_sharing_evidence_origin` | PASSED |
| 11 | `test_11_verifier_with_unknown_provenance_excluded_conservatively` | PASSED |
| 12 | `test_12_contradictory_claims_supported_by_overlapping_evidence` | PASSED |
| 13 | `test_13_repeated_evidence_submitted_under_different_identifiers` | PASSED |
| 14 | `test_14_disconnected_evidence_graphs` | PASSED |
| 15 | `test_15_large_dependency_graph_traversal_deterministic_and_fast` | PASSED |

---

## 3. Performance & Robustness Observations
- A 150-node linear dependency chain (`test_15_large_dependency_graph_traversal_deterministic_and_fast`) plus 24 other tests completed in `0.29s` total.
- Cycle detection (`_is_reachable`) and ancestry traversal (`confirmed_ancestors`) run in $O(|V_E| + |E_D|)$ per call using `collections.deque` BFS with `visited` sets.
- Duplicate edges are deduplicated deterministically via `_edge_keys`, and path/report outputs are sorted for deterministic equality.
- **Thread-safety assumption**: `EvidenceDependencyGraph` and `ProvenanceGraph` are single-process in-memory structures without internal locks; concurrent multi-threaded writes require external synchronization.
