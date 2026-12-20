# V3-F Claim–Evidence Matrix — CIRCUIT-MAS

| # | Research Claim | Supporting Implementation | Evidence / Result File | Metric & Value | Status |
| --- | --- | --- | --- | --- | :---: |
| 1 | Simulator enforces zero ground-truth leakage into controllers | `simulator/types.py`, `propagation_engine.py` | `tests/test_leakage_isolation.py`, `test_v3d_controller.py` | Schema & spy-controller tests passing (`57/57`) | **Demonstrated** |
| 2 | CRN noise alignment prevents branch-length RNG drift | `simulator/exogenous_noise.py` (BLAKE2b-64) | `tests/test_v3c_counterfactual.py` | Exact bit-for-bit invariance across divergent branches | **Demonstrated (simulator)** |
| 3 | Omission-aware loss prevents silent dropping | `simulator/types.py`, `controller/optimization_controller.py` | `results/v2_corrected/baselines_summary.csv` | `omission_rate`: `0.2822 → 0.0000`, `acc`: `0.4576 → 0.7020` | **Demonstrated** |
| 4 | Scalar-folded `GraphRiskModel` matches sklearn | `models/graph_model.py` | `results/v2_corrected/phase_d_suite.json` | `170.6×` speedup, `max_abs_diff = 1.665e-16` | **Demonstrated** |
| 5 | Topology shifts induce genuine causal sign reversal | `experiments/counterfactual_engine.py` | `research/v3/topology_generalization_audit.md` | `res_a->ver`: `+0.0850 → −0.0850`; `res_b->ver`: `+0.0650 → −0.0816` | **Demonstrated (simulator)** |
| 6 | Interaction features restore ranking under topology shift | `models/interaction_causal_estimators.py` | `results/v3/c2/v3c2_action_metrics.csv` | `topology_shift` `block` $\rho$: `+0.0253 → +0.3210` (`p=1.39e-09`); unseen `combined_shift`: `−0.1325 → +0.1914` (`p=1.49e-23`) | **Demonstrated (simulator)** |
| 7 | `StructuralOODDetector` detects graph-structure shifts | `models/interaction_causal_estimators.py` | `results/v3/c2/v3c2_structural_ood.csv` | `1.000` on `topology_shift`, `0.856` on `combined_shift`, `0.000` FP on non-topology | **Partially demonstrated** (0% sensitivity on reliability shifts) |
| 8 | Uncertainty maintains 90% coverage under combined shift | Split-conformal quantiles | `results/v3/c2/v3c2_action_metrics.csv` | `combined_shift` PI90 = `0.7911–0.8660` (< `0.90`) | **Not demonstrated (fails)** |
| 9 | V3-E outperforms V2 `circuit_mas_full` on mean loss | `controller/v3e_controller.py` | `results/v3/e/v3e_benchmark.csv` | `0.2279` vs `0.2266` (all Holm `p ≥ 0.259`) | **Not demonstrated** (statistically tied) |
| 10 | EWMA reliability feedback improves decisions | `controller/ewma_tracker.py` | `research/v3/e1_audit_report.md` | Pooled `no_ewma − full = +0.0003` (`p=0.564`); `CVaR 0.90` worse by `+0.086` on 2 scenarios | **Not demonstrated (negative finding)** |
| 11 | Findings generalize to real LLM multi-agent systems | None yet | — | Simulation-only | **Unverified** |
| 12 | Architecture is novel / patentable | None yet | `research/novelty_analysis.md` | Formal prior-art search pending | **Unverified** |
