# V3-F Statistical Methodology Audit — CIRCUIT-MAS

## 1. Verified Practices
- **Disjoint splits:** `train_seed=7001`, `val_seed=9001`, `test_seed=1001` verified non-overlapping by `check_split_disjointness()`.
- **Paired comparisons:** Identical `(seed, episode_idx)` pairs evaluated across all controllers using `paired_difference_test()` (paired t-test + Wilcoxon signed-rank) and `holm_bonferroni()` step-down correction.
- **Validation-only tuning:** Regularization `alpha`, `lambda_cost`, `block_omission_penalty`, and conformal quantiles were chosen strictly on `val_seed`.

## 2. Statistical Power Analysis (Observed Paired SD)
From `results/v3/e/v3e_manifest.json` (`v2_circuit_mas_full − v3e_dynamic_causal`, `n = 150` paired episodes/scenario):
- Observed paired std across the 6 scenarios: **min = `0.0974`**, **mean = `0.1215`**, **max = `0.1479`**.

Required paired episodes per scenario for **80% power** (two-sided paired test):

| Significance Level | Minimum Effect $\delta$ | `n` (mean SD `0.1215`) | `n` (max SD `0.1479`) |
| --- | :---: | :---: | :---: |
| Unadjusted $\alpha = 0.05$ | `0.015` | 516 | 763 |
| Unadjusted $\alpha = 0.05$ | `0.020` | 290 | 430 |
| Unadjusted $\alpha = 0.05$ | `0.030` | 129 | 191 |
| Bonferroni $\alpha = 0.05/6$ | `0.015` | **796** | **1,177** |
| Bonferroni $\alpha = 0.05/6$ | `0.020` | **448** | **663** |
| Bonferroni $\alpha = 0.05/6$ | `0.030` | **199** | **295** |

**Audit verdict:** V3-D (`n=120`) and V3-E (`n=150`) are **adequately powered for `delta ≥ 0.035`** (e.g., vs `no_intervention`), **but underpowered for detecting `0.015–0.020` differences between strong controllers (V2 vs. V3-E)** after multiple-comparison correction.

## 3. Additional Methodological Risks
- **Single test seed stream:** All 6 scenarios reused `test_seed = 1001` (with distinct episode indices). Independent multi-seed replication (e.g., 5 disjoint seeds) is recommended for publication.
- **Aggregate masking:** Averaging across 6 scenarios hid V3-E's slight losses on `topology_shift` (`−0.0180`) and `combined_shift` (`−0.0187`) offset by gains on `shared_source_dependence_shift` (`+0.0133`) and `agent_reliability_shift` (`+0.0120`).
- **CVaR uncertainty:** Empirical `CVaR 0.90` / `0.95` was reported as point estimates without bootstrap confidence intervals.
