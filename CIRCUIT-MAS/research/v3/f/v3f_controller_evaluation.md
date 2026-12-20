# V3-F Controller Evaluation Audit — CIRCUIT-MAS

## 1. Cross-Controller Comparison (`results/v3/e/v3e_benchmark.csv`, 150 paired episodes × 6 scenarios)
| Controller | Mean Loss | CVaR 0.90 | CVaR 0.95 | Task Acc. | Cost | False-Block Rate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2_circuit_mas_full` | **0.2266** | **0.3998** | 0.4655 | **0.7734** | 1.7159 | N/A (0 blocks)* |
| `v3e_dynamic_causal` | 0.2279 | 0.4441 | **0.4603** | 0.7721 | **1.6678** | N/A (0 blocks)* |
| `v2_greedy_risk_aware` | 0.2342 | 0.4379 | 0.4841 | 0.7658 | 1.7664 | 0.2210 |
| `v3d_dynamic_causal` | 0.2393 | 0.4442 | 0.4703 | 0.7607 | 1.7339 | 0.7449 |
| `independent_verification` | 0.2498 | 0.4564 | 0.5031 | 0.7502 | 1.5225 | N/A (0 blocks) |
| `no_intervention` | 0.2622 | 0.4711 | 0.5253 | 0.7378 | 0.0000 | N/A (0 blocks) |

*\*Note: Raw CSV records `0.0` via `0 / max(1, 0)`; semantically **N/A / undefined** because zero `BLOCK` actions were taken.*

## 2. Why V3-E Performs Zero `BLOCK` Actions
- Under `lambda_cost = 0.60` and `block_omission_penalty = 0.08`, non-destructive `VERIFY` (`2.33–6.02/ep`) and `REROUTE` (`3.93–4.21/ep`) strictly dominate `BLOCK` in expected decision loss.
- This is **rational** under the validation-calibrated objective (`val_loss`: `0.2208` at `bpen=0.00` → **`0.1867`** at `bpen=0.08`), though it means V3-E should be evaluated as a **verify/reroute routing controller** rather than a blocking controller.

## 3. Why V3-E Does Not Yet Beat V2 `circuit_mas_full` on Mean Loss
1. **EWMA noise:** Single-event false alarms (`alpha=0.30, thresh=0.33`, 1 invalid event → `0.405`) degraded `CVaR 0.90` by `+0.086` on `in_distribution` and `source_reliability_shift`, with zero pooled mean gain (`p = 0.5640`).
2. **Per-scenario trade-offs:** V3-E slightly led V2 on `shared_source_dependence_shift` (`+0.0133`) and `agent_reliability_shift` (`+0.0120`), tied on `source_reliability_shift`, and trailed on `topology_shift` (`−0.0180`) and `combined_shift` (`−0.0187`).
3. **Underpowered comparison:** None of the per-scenario differences survived Holm-Bonferroni correction at `n = 150`.
