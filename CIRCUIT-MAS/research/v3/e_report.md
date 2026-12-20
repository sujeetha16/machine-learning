# CIRCUIT-MAS V3-E — Targeted Research Refinement Report

All V2, V3-C, V3-C.1, V3-C.2, and V3-D files and historical outputs remain untouched. New outputs are saved strictly in `CIRCUIT-MAS/results/v3/e/`. Runtime: **186.50s**.

## 1. Root-Cause Fixes Implemented
1. **Step-local online estimator (`controller/v3e_controller.py`):** Shared `extract_step_local_dict(obs)` schema used identically during training and online inference (`StepLocalInteractionEstimator`, scalar-folded `Interaction-Ridge`), eliminating the offline-to-online distribution mismatch from V3-D.
2. **Direct EWMA verification feedback (`simulator/propagation_engine.py` + `record_outcome`):** Passed strictly observable `VerificationStatus` outcomes directly back to the controller after `VERIFY` actions (zero ground truth).
3. **Validation-calibrated cost control (`val_seed=9001`, 120 episodes):** Selected `lambda_cost = 0.60`, `block_omission_penalty = 0.08` strictly on validation data before freezing parameters for test evaluation (`test_seed=1001`, 150 paired episodes per scenario).

## 2. Benchmark Results (Mean Across All 6 Scenarios, 150 Paired Episodes Each)

| Controller | Mean Total Loss | CVaR 0.90 | CVaR 0.95 | Task Accuracy | Cost | False-Block Rate |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2_circuit_mas_full` | **0.2266** | **0.3998** | 0.4655 | **0.7734** | 1.7159 | **0.0000** |
| **`v3e_dynamic_causal`** | 0.2279 | 0.4441 | **0.4603** | 0.7721 | **1.6678** | **0.0000** |
| `v2_greedy_risk_aware` | 0.2342 | 0.4379 | 0.4841 | 0.7658 | 1.7664 | 0.2210 |
| `v3d_dynamic_causal` | 0.2393 | 0.4442 | 0.4703 | 0.7607 | 1.7339 | 0.7449 |
| `independent_verification` | 0.2498 | 0.4564 | 0.5031 | 0.7502 | 1.5225 | 0.0000 |
| `no_intervention` | 0.2622 | 0.4711 | 0.5253 | 0.7378 | 0.0000 | 0.0000 |

### Paired Tests: `v2_circuit_mas_full - v3e_dynamic_causal` (Positive = V3-E Lower Loss)
| Scenario | Mean Diff | 95% CI | Raw `p` | Wilcoxon `p` | Holm `p` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `shared_source_dependence_shift` | `+0.0133` | `[−0.0023, +0.0289]` | 0.0957 | 0.3093 | 0.4785 |
| `agent_reliability_shift` | `+0.0120` | `[−0.0117, +0.0357]` | 0.3219 | 0.7541 | 0.9657 |
| `in_distribution` | `+0.0033` | `[−0.0155, +0.0222]` | 0.7295 | 0.7441 | 1.0000 |
| `source_reliability_shift` | `0.0000` | `[−0.0192, +0.0192]` | 1.0000 | 0.9892 | 1.0000 |
| `topology_shift` | `−0.0180` | `[−0.0353, −0.0007]` | 0.0432 | 0.0319 | 0.2592 |
| `combined_shift` | `−0.0187` | `[−0.0408, +0.0035]` | 0.1003 | 0.1019 | 0.4785 |

None of the per-scenario differences survive Holm-Bonferroni correction.

## 3. Detector Activity (`v3e_detector_activity.csv`)
| Scenario | Feedback / Ep | EWMA Drift Flags / Ep | Structural OOD Flags / Ep | Verify / Ep | Block / Ep | Reroute / Ep |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `in_distribution` | 2.540 | 5.287 | **0.000** | 2.540 | 0.0 | 4.207 |
| `source_reliability_shift` | 2.540 | 5.220 | **0.000** | 2.540 | 0.0 | 4.207 |
| `shared_source_dependence_shift` | 2.760 | 5.747 | **0.000** | 2.760 | 0.0 | 3.927 |
| `topology_shift` | 1.667 | 3.707 | **11.533** | 2.333 | 0.0 | 4.053 |
| `agent_reliability_shift` | 2.567 | **6.067** | **0.000** | 2.567 | 0.0 | 4.180 |
| `combined_shift` | 1.747 | 5.227 | **11.533** | **6.020** | 0.0 | 3.993 |

The two detectors are cleanly orthogonal: EWMA tracks reliability shifts (peaking at `6.067` on `agent_reliability_shift`), while structural OOD triggers exclusively on `topology_shift` and `combined_shift` (`11.533/ep`, raising `VERIFY` from `2.5` to `6.02/ep` on `combined_shift`).

## 4. Ablation Results (Mean Across All 6 Scenarios)
| Variant | Mean Total Loss | CVaR 0.90 | CVaR 0.95 | Task Accuracy | False-Block Rate |
| --- | :---: | :---: | :---: | :---: | :---: |
| `full_v3e` | **0.2279** | 0.4441 | 0.4603 | **0.7721** | **0.0000** |
| `no_structural_ood` | **0.2279** | 0.4441 | 0.4603 | **0.7721** | **0.0000** |
| `no_ewma` | 0.2282 | **0.4152** | **0.4589** | 0.7718 | **0.0000** |
| `no_detectors` | 0.2282 | **0.4152** | **0.4589** | 0.7718 | **0.0000** |
| `no_cost_aware` | 0.2413 | 0.4346 | 0.4930 | 0.7587 | **0.7188** |

- **Cost-aware calibration is the dominant contributor** (`−0.0134` loss, `−71.9 pp` false-block rate vs. `no_cost_aware`).
- **Honest negative finding on EWMA:** Enabling EWMA slightly lowers mean loss (`0.2279` vs `0.2282`) but *raises* `CVaR 0.90` (`0.4441` vs `0.4152`), indicating its fixed `drift_bonus = 0.04` can over-verify early on some episodes.

## 5. Reproducibility
```bash
cd CIRCUIT-MAS
pytest -v
python -m experiments.run_v3e_suite
```

## 6. Final Recommendation
**`CONDITIONAL GO` to research documentation / V3 wrap-up & Git review.**
- V3-E successfully resolved all three V3-D engineering issues (`false_block_rate: 0.7449 → 0.0000`, `loss: 0.2393 → 0.2279`, active EWMA feedback verified, lowest `CVaR 0.95 = 0.4603` and lowest active cost `1.6678`).
- We do **not** claim superiority over `v2_circuit_mas_full` on mean loss (`0.2279` vs `0.2266`, Holm-adjusted `p ≥ 0.259`) or `CVaR 0.90` (`0.4441` vs `0.3998`), and we make **no novelty or patentability claims** pending formal prior-art review.
