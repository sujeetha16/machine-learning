# CIRCUIT-MAS V3-C.2 — Interaction-Aware Causal Estimators & Structural OOD Report

All V2, V3-C, and V3-C.1 files and outputs remain untouched. New outputs are saved strictly in `CIRCUIT-MAS/results/v3/c2/`. Runtime: **158.92s**.

## 1. Interaction Feature Specification
Preserved all 27 `EXTENDED_FEATURE_COLUMNS` and added **7 edge one-hot indicators + `7 × 7 = 49` `edge × topology` interaction features** (`83` total columns) in `models/interaction_causal_estimators.py` (`build_interaction_matrix`).
- Interacted topology columns: `shortcut_res_a_exec_exists`, `shortcut_res_b_exec_exists`, `res_b_verifier_exists`, `outage_detected`, `graph_num_edges`, `alt_paths_from_sender`, `shortest_path_receiver_exec`.
- Offline vs. online timing note: the interaction features are derived from observable graph structure at step `t`; in online deployment (V3-D), message statistics must be restricted strictly to steps `≤ t`.
- **MLP intentionally deferred:** On `~840–4,200` tabular rows with 7 discrete edges, regularized `interaction_ridge` and shallow tree ensembles (`max_depth=4` / `3`) provide lower variance and direct interpretability without adding neural-network dependencies.

## 2. Estimator Comparison (`LOO_mixed_no_combined_shift`, `val_seed=9001`, `test_seed=1001`)

### `topology_shift` (`block` action)
| Model | MAE | RMSE | Spearman $\rho$ | Sign Acc. | PI90 Cov. |
| --- | :---: | :---: | :---: | :---: | :---: |
| `ridge` (additive) | 0.0929 | 0.1200 | +0.0253 | 0.7661 | 0.8458 |
| `lasso` (additive) | 0.0936 | 0.1201 | −0.0029 | 0.6684 | 0.8458 |
| **`interaction_ridge`** | **0.0822** | 0.1085 | **+0.3210** | **0.8021** | 0.8934 |
| `random_forest` | 0.0832 | **0.1076** | +0.2839 | 0.7789 | **0.8977** |
| `hist_gb` | 0.0839 | 0.1096 | +0.2058 | 0.7763 | 0.8847 |

### Unseen `combined_shift` (`block` action)
| Model | MAE | RMSE | Spearman $\rho$ | Sign Acc. | PI90 Cov. |
| --- | :---: | :---: | :---: | :---: | :---: |
| `ridge` (additive) | 0.1282 | 0.1619 | −0.1325 | 0.6359 | 0.6816 |
| `lasso` (additive) | 0.1238 | 0.1563 | −0.1349 | 0.5461 | 0.6902 |
| `interaction_ridge` | 0.1062 | 0.1377 | +0.1914 | **0.6406** | 0.7911 |
| **`random_forest`** | **0.1053** | **0.1359** | **+0.2114** | 0.6359 | 0.8098 |
| `hist_gb` | 0.1080 | 0.1390 | +0.1049 | 0.6359 | **0.8156** |

### Paired Statistical Tests: `|err(ridge)| - |err(interaction_ridge)|` (`block`)
- `in_distribution`: `mean = −0.00003`, 95% CI `[−0.00074, +0.00067]`, `p = 0.932` (no degradation).
- `topology_shift`: **`mean = +0.0108`**, 95% CI `[+0.0073, +0.0142]`, **`p = 1.39e-09`**.
- `combined_shift` (unseen): **`mean = +0.0220`**, 95% CI `[+0.0178, +0.0262]`, **`p = 1.49e-23`**.

## 3. Decision Metrics (`allow` = 0.0 reference, mean across all 6 scenarios)
| Model | Best-Action Acc. | Policy Regret | Incorrect Int. Rate | Allow-Optimal Acc. |
| --- | :---: | :---: | :---: | :---: |
| **`interaction_ridge`** | **0.4234** | 0.0152 | **0.0370** | 0.0082 |
| `random_forest` | 0.4148 | **0.0133** | 0.0404 | 0.0036 |
| `hist_gb` | 0.3967 | 0.0203 | 0.0466 | **0.0286** |
| `lasso` | 0.3894 | 0.0198 | 0.0570 | 0.0000 |
| `ridge` | 0.4059 | 0.0237 | 0.0740 | 0.0215 |

## 4. Structural OOD Detection vs. Standardized L2
| Scenario | `structural_ood_rate` | `l2_ood_rate` |
| --- | :---: | :---: |
| `in_distribution` | **0.0000** | 0.0514 |
| `source_reliability_shift` | **0.0000** | 0.0514 |
| `shared_source_dependence_shift` | **0.0000** | 0.0786 |
| `agent_reliability_shift` | **0.0000** | 0.0514 |
| `topology_shift` | **1.0000** | 0.1686 |
| `combined_shift` | **0.8559** | 0.1715 |

## 5. Honest Negative Findings & Remaining Limitations
1. **`allow_optimal_accuracy` is very low (`0.000–0.029`) across all models:** Even when `allow` is strictly optimal, estimators frequently predict a small positive gain for `verify` or `reroute`. In V3-D, intervention costs naturally act as a margin against unnecessary actions — this must be evaluated explicitly.
2. **PI90 coverage under unseen `combined_shift`:** Improves from `0.6816` (`ridge`) to **`0.7911–0.8156`** (`interaction_ridge` / `random_forest` / `hist_gb`), yet still falls short of nominal `0.90`. Finite-sample split-conformal coverage guarantees do not hold under distribution shift.
3. **No claims of universal superiority or novelty:** Findings apply to the controlled 6-agent simulator.
