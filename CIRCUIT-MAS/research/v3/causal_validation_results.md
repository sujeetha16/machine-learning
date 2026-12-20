# Causal Validation Results — CIRCUIT-MAS V3-C

All outputs are saved in `CIRCUIT-MAS/results/v3/` (`v3c_causal_validation.csv`, `v3c_validation_manifest.json`). Runtime: **56.53s**.

## 1. Dataset Splits (Verified Disjoint)
- **Train:** `seed=7001`, `120` episodes, `840` paired edge groups (`in_distribution`).
- **Validation:** `seed=9001`, `60` episodes, `420` paired edge groups (`in_distribution`). Used strictly for `alpha` selection and residual quantile $q_{0.90}$.
- **Test:** `seed=1001`, `100` episodes per scenario (`700` groups each, `694` on topology/combined shifts).

Selected `alpha` values:
- `causal_ridge`: `block=0.1`, `verify=100.0`, `reroute=100.0`.
- `causal_lasso`: `block=0.1`, `verify=1.0`, `reroute=1.0`.

## 2. Per-Scenario Results — `block` Action (`causal_ridge` vs. Baselines)

| Scenario | `causal_ridge` MAE | `v2_heuristic` MAE | `causal_ridge` $\rho$ | `v2_heuristic` $\rho$ | `causal_ridge` Sign Acc | Top-2 Prec. | PI90 Coverage |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `in_distribution` | **0.0861** | 0.1026 | **0.5643** | 0.4467 | **0.8891** | **1.000** | 0.891 |
| `source_reliability_shift` | **0.0852** | 0.1019 | **0.5709** | 0.4519 | **0.8995** | **1.000** | 0.897 |
| `shared_source_dependence_shift` | **0.0881** | 0.1035 | **0.5595** | 0.4442 | **0.8807** | **1.000** | 0.893 |
| `agent_reliability_shift` | **0.0962** | 0.1102 | **0.4705** | 0.4254 | **0.8073** | **1.000** | 0.829 |
| `topology_shift` | 0.1126 | **0.0898** | −0.0216 | −0.0265 | 0.5450 | 0.000 | 0.745 |
| `combined_shift` | 0.1348 | **0.1097** | −0.1200 | −0.0907 | 0.4424 | 0.000 | 0.648 |

## 3. Mean Across All 6 Scenarios (`block` Action)

| Estimator | MAE | RMSE | Spearman $\rho$ | Sign Acc. | Top-2 Prec. | PI90 Coverage |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `causal_lasso` | **0.1004** | **0.1247** | **0.3379** | 0.7429 | **0.6667** | 0.8153 |
| `causal_ridge` | 0.1005 | 0.1248 | 0.3373 | **0.7440** | **0.6667** | 0.8172 |
| `claim_error_proxy` | 0.1027 | 0.1290 | 0.2277 | 0.6550 | 0.4167 | 0.9109 |
| `v2_heuristic` | 0.1030 | 0.1281 | 0.2752 | 0.6550 | 0.5000 | 0.9171 |
| `mean_baseline` | 0.1041 | 0.1305 | 0.0000 | 0.6550 | 0.2500 | 0.9317 |

## 4. Key Findings & Honest Failure Modes

1. **Strong in-distribution and non-topology transfer:** When graph structure is preserved, `causal_ridge`/`causal_lasso` achieve **Top-2 precision = 1.000**, **sign accuracy 0.81–0.90**, and **Spearman $\rho$ 0.47–0.57**, substantially outperforming every baseline.
2. **Severe failure under structural topology shifts:** Under `topology_shift` and `combined_shift` (where `researcher_b` drops out and shortcut `researcher_a -> executor` appears), the static `in_distribution`-trained `block` model degrades sharply ($\rho = -0.022$ to $-0.120$, sign accuracy `0.44–0.55`, PI90 coverage `0.65–0.75`). This **directly motivates dynamic/online adaptation and topology-conditioned training in V3-D**.
3. **Uncertainty under-coverage under shift:** Empirical 90% prediction-interval coverage drops from `~0.89` in-distribution to `0.65` under `combined_shift`, confirming that correlation alone does not guarantee calibration under shift.
4. **Action-specific differences:** `verify` and `reroute` show lower baseline variance than `block` (`in_distribution` MAE: `0.0646` for `verify`, `0.0783` for `reroute`, `0.0861` for `block`), confirming the need for separate action-specific models.
