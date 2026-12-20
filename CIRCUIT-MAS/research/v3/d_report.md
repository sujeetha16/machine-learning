# CIRCUIT-MAS V3-D — Dynamic Causal Adaptive Controller Report

All V2, V3-C, V3-C.1, and V3-C.2 files and outputs remain untouched. New outputs are saved strictly in `CIRCUIT-MAS/results/v3/d/`. Runtime: **155.04s**.

## 1. Architecture & Mathematical Formulation
- **Controller:** `controller/dynamic_causal_controller.py` (`DynamicCausalController`)
- **Primary causal estimator:** V3-C.2 `interaction_ridge` (fit on `LOO_mixed_no_combined_shift`, `train_seed=7001`, `val_seed=9001`).
- **Dual shift detectors:**
  1. `StructuralOODDetector` (graph-structure shifts — binary flags & structural degree/path ranges).
  2. `EWMAReliabilityTracker` (`controller/ewma_tracker.py`): $z_t = (1-\alpha)z_{t-1} + \alpha \cdot \mathbb{I}[\text{status} = \text{VERIFIED\_INVALID}]$, strictly observable, zero ground truth.
- **Cost-aware action selection:**
  $$\text{score}(a) = \hat{\Delta}_e(a) - \text{risk\_margin}(a) - \lambda_{\text{cost}} \cdot \text{cost}(a)$$
  with `score(allow) = 0.0`.
- **Validation-calibrated `lambda_cost`:** Selected `0.05` strictly on `val_seed=9001` (`val_loss = 0.1983` at `0.05`, `0.2150` at `0.15/0.30`, `0.2000` at `0.60`).

## 2. Benchmark Results (Mean Across All 6 Scenarios, 120 Paired Episodes Each)

| Controller | Mean Total Loss | CVaR 0.90 | CVaR 0.95 | Task Accuracy | Cost | False-Block Rate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2_circuit_mas_full` | **0.2296** | **0.3994** | **0.4665** | **0.7704** | 1.7158 | **0.0000** |
| `v2_greedy_risk_aware` | 0.2378 | 0.4339 | 0.4835 | 0.7622 | 1.7663 | 0.2165 |
| `v3d_dynamic_causal` | 0.2399 | 0.4323 | 0.4727 | 0.7601 | 1.7348 | **0.7424** |
| `independent_verification` | 0.2531 | 0.4558 | 0.5404 | 0.7469 | 1.5225 | 0.0000 |
| `no_intervention` | 0.2656 | 0.4692 | 0.5386 | 0.7344 | 0.0000 | 0.0000 |
| `fixed_threshold` | 0.2656 | 0.4692 | 0.5386 | 0.7344 | 0.0000 | 0.0000 |
| `random_blocking` | 0.2839 | 0.4994 | 0.5315 | 0.7150 | 1.7773 | 0.6912 |

### Paired Comparison: `v2_circuit_mas_full - v3d_dynamic_causal` (Positive = V3-D Lower Loss)
- `topology_shift`: **`+0.0125`**, 95% CI `[−0.0086, +0.0336]`, `p = 0.247`, Holm `p = 0.808` (directionally favors V3-D, **not statistically significant**).
- `in_distribution`: `−0.0150`, Holm `p = 0.808`.
- `source_reliability_shift`: `−0.0175`, Holm `p = 0.787`.
- `shared_source_dependence_shift`: `−0.0133`, Holm `p = 0.808`.
- `agent_reliability_shift`: `−0.0208`, Holm `p = 0.787`.
- `combined_shift`: `−0.0075`, Holm `p = 0.808`.

## 3. Ablation Study (Mean Across All 6 Scenarios)

| Variant | Mean Total Loss | CVaR 0.90 | CVaR 0.95 | Task Accuracy | Cost |
| --- | :---: | :---: | :---: | :---: | :---: |
| `full_v3d` | 0.2399 | 0.4323 | 0.4727 | 0.7601 | 1.7348 |
| `no_cost_aware` | 0.2415 | 0.4337 | 0.4883 | 0.7585 | 1.7305 |
| `no_ewma` | 0.2399 | 0.4323 | 0.4727 | 0.7601 | 1.7348 |
| `no_structural_ood` | 0.2401 | 0.4319 | 0.4724 | 0.7599 | 1.7348 |
| `no_detectors` | 0.2401 | 0.4319 | 0.4724 | 0.7599 | 1.7348 |

## 4. Honest Negative Findings & Root Causes
1. **V3-D does NOT beat `v2_circuit_mas_full` overall:** It beats `no_intervention` (`0.2399` vs `0.2656`), `independent_verification` (`0.2531`), and beats `v2_greedy_risk_aware` on tail risk (`CVaR 0.90: 0.4323 vs 0.4339`, `CVaR 0.95: 0.4727 vs 0.4835`), and directionally wins on `topology_shift` (`+0.0125`), **but trails `v2_circuit_mas_full` (`0.2296`, `false_block_rate = 0.0000`)**.
2. **Root cause 1 — Aggressive blocking (`false_block_rate = 0.7424`):** Calibration picked `lambda_cost = 0.05` on 60 validation episodes (nearly tied with `0.60` at `0.1983` vs `0.2000`), leaving `BLOCK` insufficiently penalized relative to `VERIFY`.
3. **Root cause 2 — Offline-to-online feature mismatch:** `interaction_ridge` was trained on episode-aggregated edge features (`edge_hits = 10–40`), while online V3-D fed single-message proxies (`edge_hits = 1–4`, `outage_detected = 0.0`).
4. **Root cause 3 — Dormant EWMA detector:** `full_v3d` and `no_ewma` produced identical metrics (`0.2399`) because `VERIFIED_INVALID` feedback is dropped on delivery and rarely propagates into subsequent observations within a 4-hop episode.

## 5. Reproducibility
```bash
cd CIRCUIT-MAS
pytest -v
python -m experiments.run_v3d_suite
```

## 6. Recommendation
**`CONDITIONAL GO` (to targeted V3-E refinement — NOT claiming superiority):**
1. Fix the **EWMA feedback channel** so the controller observes verification outcomes directly from its own `VERIFY` decisions (not only forwarded child messages).
2. Train `interaction_ridge` directly on **step-local online features** (eliminating the offline-to-online mismatch).
3. Test `lambda_cost = 0.60` (and larger `val_seed` sample size) to eliminate the `74.2%` false-block rate.
4. Keep reporting **no claims of novelty or patentability** pending verified prior-art review.
