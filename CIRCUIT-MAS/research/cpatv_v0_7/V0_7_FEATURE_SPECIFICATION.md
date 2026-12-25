# CIRCUIT-MAS v0.7 — Feature Specification

1. **Meaningful 4-Layer Spatial Observatory**: Separates Agents, Claims, Evidence, and Verifiers into deterministic spatial layers with 3D/2D view toggling and Fit/Reset Camera.
2. **Causal Propagation Lab**: Traces supporting evidence, upstream ancestors, downstream dependent claims, origin families, dependency paths, and remaining uncertainty from live backend state.
3. **Counterfactual Intervention Workbench**: Compares 5 strategies (`NO_VERIFICATION`, `SINGLE_DISTINCT_VERIFIER`, `MULTI_DISTINCT_VERIFIERS`, `REQUEST_EVIDENCE`, `ABSTAIN`) using `PropagationAwareVerificationAllocator` without inventing outcome probabilities.
4. **Investigation Timeline**: Chronological session-only event stream with explicit `PLANNED`, `EXECUTED`, `VERIFIED`, `REJECTED`, `ABSTAINED`, and `RECORDED` lifecycle badges.
5. **Structured Command Interface**: Executes `Find <id>`, `Investigate <claim_id>`, `Trace upstream <id>`, `Trace downstream <id>`, `Show shared evidence origins`, `Show unknown provenance`, and `Inspect verifier <verifier_id>`.
6. **Contextual Inspector**: Displays entity metadata, lineage, correlation warnings, verification plans, controller decisions, and related audit events.
