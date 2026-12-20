# V3-F.1 Independent Documentation Verification Report — CIRCUIT-MAS

> **Mode:** Independent verification against raw CSV/JSON sources and Git history.
> **Branch:** `research/v3-dynamic-causal-validation` (`5ae357f`) | **Protected `main`:** `e232aff` (untouched).

## 1. Document Integrity (8/8 Passed)
All eight files under `CIRCUIT-MAS/research/v3/f/` exist, are non-empty, and contain no conflicting versions:
- `v3f_repository_audit.md` (`3,294` bytes)
- `v3f_claim_evidence_matrix.md` (`2,947` bytes)
- `v3f_causal_validity_audit.md` (`1,796` bytes)
- `v3f_statistical_methodology_audit.md` (`2,324` bytes)
- `v3f_controller_evaluation.md` (`2,142` bytes)
- `v3f_independent_evaluation_protocol.md` (`2,166` bytes)
- `v3f_novelty_and_patent_readiness.md` (`2,024` bytes)
- `v3f_final_research_readiness_report.md` (`4,298` bytes)

## 2. Independent Raw-Source Claim Verification (100% Exact Match)
| Claim | Raw Source File | Independently Reproduced Value | Status |
| --- | --- | --- | :---: |
| Inference optimization | `results/v2_corrected/phase_d_suite.json` | `170.6×`, `max_abs_diff = 1.665e-16` | **Exact match** |
| V1 implied omission & acc. | `results/baselines_summary.csv` | `omit = 0.2822`, `acc = 0.4576` | **Exact match** |
| V2 `circuit_mas_full` | `results/v2_corrected/baselines_summary.csv` | `loss = 0.2980`, `acc = 0.7020`, `omit = 0.0000` | **Exact match** |
| V3-C.2 `topology_shift` `block` $\rho$ | `results/v3/c2/v3c2_action_metrics.csv` | `ridge = +0.0253`, `inter = +0.3210`, `PI90 = 0.8934` | **Exact match** |
| V3-C.2 `combined_shift` `block` $\rho$ | `results/v3/c2/v3c2_action_metrics.csv` | `ridge = −0.1325`, `inter = +0.1914`, `PI90 = 0.7911` | **Exact match** |
| V3-C.2 paired `t` p-values | `results/v3/c2/v3c2_manifest.json` | `topo: 1.39e-09`, `comb: 1.49e-23` | **Exact match** |
| `StructuralOODDetector` | `results/v3/c2/v3c2_structural_ood.csv` | `topo = 1.0000`, `comb = 0.8559`, `in_dist = 0.0000` | **Exact match** |
| V3-E benchmark means | `results/v3/e/v3e_benchmark.csv` | `V2 = 0.2266`, `V3-E = 0.2279`, `CVaR95 = 0.4603`, `cost = 1.6678` | **Exact match** |
| V3-E zero-`BLOCK` & EWMA flags | `results/v3/e/v3e_detector_activity.csv` | `max mean_block_actions = 0.0`, `in_dist ewma_flags = 5.287` | **Exact match** |
| V3-F power calculation | `results/v3/e/v3e_manifest.json` + `scipy.stats` | `SD: 0.0974–0.1479` (mean `0.1215`); `Bonf 0.05/6`, 80% power: `0.015 → 796–1,177`, `0.020 → 448–663`, `0.030 → 199–295` | **Exact match** |

## 3. Statistical Power Clustering Caveat
The sample-size table (`796–1,177`, `448–663`, `199–295`) is a **paired-episode planning approximation** treating episodes within a scenario as independent draws. **Episodes nested within seeds are not equivalent to independent seeds:** 5 seeds × 500 episodes must **not** be pooled and analyzed as 2,500 independent observations. Future evaluations should report seed-level means or use cluster-aware bootstrap uncertainty over the independent seed units.

## 4. Corrections Made
No factual corrections to the 8 V3-F documents were required — every verified metric matched its raw JSON/CSV source identically. This document adds the explicit multi-seed clustering caveat for the statistical power table.

## 5. Final Audit Recommendation
**PASS — Ready for Stage B documentation-only Git checkpoint.** (Documentation preservation confirms record integrity, not universal scientific validation of the system; V3-F caveats remain active.)
