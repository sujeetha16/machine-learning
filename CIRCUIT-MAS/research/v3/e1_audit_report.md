# Independent Research Validation Audit — CIRCUIT-MAS V3-E.1

> **Mode:** Strict read-only audit. No source files, existing reports, historical outputs, branches, or Git history were modified. Nothing committed or pushed.

---

## 1. Benchmark Reproducibility (V3-D vs. V3-E Baselines)
- **Seeds & splits:** Verified disjoint across both suites (`train_seed=7001`, `val_seed=9001`, `test_seed=1001`).
- **Why V2 baselines differed slightly between V3-D and V3-E:**
  - `run_v3d_suite.py` ran **`num_test_ep = 120`** episodes/scenario (`no_intervention = 0.2656`, `v2_circuit_mas_full = 0.2296`).
  - `run_v3e_suite.py` ran **`num_test_ep = 150`** episodes/scenario (`no_intervention = 0.2622`, `v2_circuit_mas_full = 0.2266`).
  - Both used identical scenario configs and paired RNG streams; the difference is purely episode count (`120` vs. `150`).

## 2. False-Block Analysis
- **Exact metric formula:** `pooled_false_block_rate = total_false_blocks / max(1, total_blocks)`.
- **Actual V3-E counts (`results/v3/e/v3e_detector_activity.csv`):** **`mean_block_actions = 0.0` across ALL 6 scenarios.**
- **Audit finding:** V3-E's `false_block_rate = 0.0000` reflects **complete suppression of `BLOCK`**, *not* selective high-precision blocking. Under `lambda_cost = 0.60, block_omission_penalty = 0.08`, 100% of active interventions shifted to `VERIFY` (`2.33–6.02/ep`) and `REROUTE` (`3.93–4.21/ep`). This genuinely lowered total decision loss (`0.2393 → 0.2279`), but should not be misread as "high-precision blocking."

## 3. EWMA Reliability Tracker Audit
- **Observable feedback:** **VERIFIED** (`record_outcome` receives only `VerificationStatus` from `VERIFY` actions — zero ground truth).
- **Single-event false-alarm bug verified:**
  - Configuration: `alpha = 0.30`, `baseline = 0.15`, `drift_threshold = 0.18` → trigger threshold = `0.330`.
  - After **one** `VERIFIED_INVALID` event: `(1 − 0.30) × 0.15 + 0.30 × 1.0 =` **`0.405 > 0.330` → `TRIGGERED = True`.**
  - Consequently, EWMA generated **`5.287` false drift flags per episode in `in_distribution`** (and `5.220` in `source_reliability_shift`, `6.067` in `agent_reliability_shift`).

## 4. EWMA Causal Contribution (Paired `full_v3e` vs. `no_ewma`, 150 eps × 6 scenarios)

| Scenario | `no_ewma − full_v3e` | 95% CI | `t` `p`-value | `CVaR 0.90` (`full` vs. `no_ewma`) |
| --- | :---: | :---: | :---: | :---: |
| `in_distribution` | `−0.0013` | `[−0.0045, +0.0019]` | 0.4160 | **`0.4200` vs. `0.3341`** (+0.0859 worse) |
| `source_reliability_shift` | `−0.0020` | `[−0.0055, +0.0015]` | 0.2582 | **`0.4250` vs. `0.3386`** (+0.0864 worse) |
| `shared_source_dependence_shift` | `+0.0027` | `[+0.0001, +0.0053]` | 0.0451 | `0.3280` vs. `0.3280` |
| `topology_shift` | `+0.0007` | `[−0.0006, +0.0020]` | 0.3189 | `0.4278` vs. `0.4278` |
| `agent_reliability_shift` | `+0.0020` | `[−0.0019, +0.0059]` | 0.3189 | `0.5364` vs. `0.5353` |
| `combined_shift` | `0.0000` | `[0.0000, 0.0000]` | 1.0000 | `0.5276` vs. `0.5276` |
| **POOLED (`n = 900`)** | **`+0.0003`** | **`[−0.0008, +0.0015]`** | **`0.5640`** (Wilcoxon `0.9316`) | — |

**Finding:** EWMA produces **no statistically significant mean loss improvement** (`p = 0.5640` pooled) and **severely degrades `CVaR 0.90` in `in_distribution` and `source_reliability_shift` (+0.086)**.

## 5. Cost-Aware Calibration Audit (`v3e_val_calibration.csv`)
| `lambda_cost` | `block_omission_penalty` | Validation Mean Loss (`val_seed=9001`, 120 eps) |
| :---: | :---: | :---: |
| 0.05 | 0.00 | 0.2200 |
| 0.15 | 0.00 | 0.2200 |
| 0.30 | 0.00 | 0.2175 |
| 0.60 | 0.00 | 0.2208 |
| 1.00 | 0.00 | 0.2158 |
| 0.30 | 0.08 | 0.1942 |
| **0.60** | **0.08** | **`0.1867`** |

Strictly validation-only selection is verified; adding `block_omission_penalty = 0.08` drove a genuine `−0.0341` validation gain that generalized cleanly to test (`0.2393 → 0.2279`).

## 6. Final Research Judgement
1. **Verified:** Reproducibility, strict train/val/test isolation, zero ground-truth leakage, genuine V3-E gain over V3-D (`0.2393 → 0.2279`), competitive performance with `v2_circuit_mas_full` (`0.2279` vs `0.2266`, no significant difference after Holm-Bonferroni), lowest `CVaR 0.95` (`0.4603`), and lowest active cost (`1.6678`).
2. **Unsupported / overstated:** "Zero false-block rate" is suppression of `BLOCK` (not selective blocking); EWMA does not improve mean loss (`p = 0.5640`) and hurts `CVaR 0.90` on two scenarios.
3. **EWMA recommendation:** **Disable** `use_ewma` (or recalibrate `alpha` / `drift_threshold` so ≥2–3 consecutive invalid events are required) in future iterations.
4. **Git readiness:** **READY for Git review** on branch `research/v3-dynamic-causal-validation`, with all V3-E.1 caveats preserved honestly in documentation.
