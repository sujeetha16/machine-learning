# V3-F Repository & Implementation Audit — CIRCUIT-MAS

- **Authoritative Branch:** `research/v3-dynamic-causal-validation` (`5ae357ff4f72d7453944d585b4d550d75b55c0bc`)
- **Protected Baseline:** `main` at `e232aff` (untouched)
- **Working Tree:** Clean before V3-F doc creation
- **Test Status (verified at freeze):** `57 passed in 49.72s` (`pytest -v`)

## 1. Architecture Verified Across Phases
| Phase | Primary Modules | Preserved Outputs | Audit Status |
| --- | --- | --- | --- |
| V1 | `simulator/`, `controller/baselines.py`, `experiments/run_simulation.py` | `results/exp001_*`, `results/baselines_*` | Historical baseline intact (omission loophole documented in V2). |
| V2 | `simulator/types.py`, `propagation_engine.py`, `models/graph_model.py`, `controller/optimization_controller.py`, `experiments/evaluate.py` | `results/v2_corrected/` | Corrected partition `harm + omit + acc = 1.0`, scalar-folded `GraphRiskModel` (`170.6×`, `1.665e-16` max diff). |
| V3-B | `simulator/dynamic_config.py`, `configs/v3/*.yaml` | Verified via 14 tests | Backward-compatible when `dynamic_scenario.enabled: false`. |
| V3-C | `simulator/exogenous_noise.py`, `experiments/counterfactual_engine.py`, `experiments/generate_causal_dataset.py`, `models/causal_effect_estimator.py` | `results/v3/v3c_*` | Stateless BLAKE2b-64 CRN alignment verified. |
| V3-C.1 | `experiments/run_v3c1_suite.py`, `TOPOLOGY_FEATURE_COLUMNS` (11 features) | `results/v3/c1/` | Causal sign reversal independently verified. |
| V3-C.2 | `models/interaction_causal_estimators.py`, `experiments/run_v3c2_suite.py` | `results/v3/c2/` | 83-column `edge × topology` matrix verified; `StructuralOODDetector` verified. |
| V3-D | `controller/ewma_tracker.py`, `controller/dynamic_causal_controller.py`, `experiments/run_v3d_suite.py` | `results/v3/d/` | Offline/online feature mismatch & dormant EWMA documented. |
| V3-E | `controller/v3e_controller.py`, `experiments/run_v3e_suite.py` | `results/v3/e/` | Step-local alignment & direct `record_outcome` hook verified; EWMA false-alarm bug documented in V3-E.1. |

## 2. Documented Discrepancies (Not Silently Fixed)
1. **Metric naming (`false_block_rate`):** In `experiments/evaluate.py`, `total_false_blocks / max(1, total_blocks)` returns `0.0` when `total_blocks == 0` (V3-E). Semantically it is **N/A / undefined**, not perfect blocking precision.
2. **EWMA calibration (`controller/ewma_tracker.py`):** In V3-E (`alpha=0.30, baseline=0.15, threshold=0.18`), a single `VERIFIED_INVALID` event jumps EWMA to `0.405 > 0.330`, causing `5.287` false alarms/ep in `in_distribution`.
3. **V3-C.2 `allow_optimal_accuracy`:** Offline `compute_decision_metrics()` omits intervention cost penalties (`allow = 0.0` vs cost-free `verify`/`reroute` predictions), producing artificially low `0.000–0.029` scores.
4. **Offline vs. online `StructuralOODDetector`:** In `controller/v3e_controller.py`, `_is_structural_ood()` uses fast shortcut edge checks rather than calling `StructuralOODDetector.detect_structural()` on full graph ranges (outages/degree drops are not directly signaled in `AgentObservation`).
5. **Statistical sample size:** V3-D (`n=120`) and V3-E (`n=150`) are underpowered for detecting `0.015–0.020` per-scenario effect sizes after Holm-Bonferroni correction.
