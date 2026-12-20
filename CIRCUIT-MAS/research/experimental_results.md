# Experimental Results — CIRCUIT-MAS

> **Historical Record Notice:** Pre-correction v1 results remain preserved unmodified in `results/`. All post-correction v2 outputs are stored in `results/v2_corrected/`.

## 1. Vectorization Benchmark (`GraphRiskModel`)

Measured on 2,000 observable message records (`results/v2_corrected/phase_d_suite.json`):
- **Reference scikit-learn:** `0.889451 s`
- **Scalar-folded linear model:** `0.005214 s`
- **Speedup:** **`170.6×`**
- **Maximum absolute difference:** **`1.665e-16`** (machine precision)

## 2. Experiment 001 — Controlled Error Propagation Intervention (1,000 paired episodes, seed `2026`, blocked edge `researcher_a -> analyst`)

| Version | Scenario | Harmful Rate | Error Prop. Rate | Incorrect to Exec. | Task Accuracy | Cost | False Int. Rate |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 (pre-correction) | A: No Intervention | 0.2119 | 0.6107 | 6.587 | 0.7881 | 0.000 | 0.0000 |
| v1 (pre-correction) | B: Targeted Block | 0.2284 | 0.5686 | 5.359 | 0.7716 | 1.500 | 0.6669 |
| v2 (corrected) | A: No Intervention | 0.2119 | 0.6107 | 6.587 | 0.7881 | 0.000 | 0.0000 |
| v2 (corrected) | B: Targeted Block | 0.2284 | **0.5284** | 5.359 | 0.7716 | 1.500 | 0.6669 |

- **Paired Delta (A − B) `harmful_action_rate`:** `−0.0165` (`95% CI: [−0.0247, −0.0083]`, `p = 8.004e-05`).
- Fixing the propagation bug lowered Scenario B's measured propagation rate from `0.5686` to `0.5284` because blocked incorrect messages are no longer counted as propagated. Blind static blocking still slightly harms final decision accuracy because `false_int = 0.6669`.

## 3. Baseline Benchmark — v1 vs. v2 Corrected (500 paired episodes, seed `1001`)

### Pre-correction v1 (`results/baselines_summary.csv` — omission-gameable risk-only utility)
- `greedy_risk_aware` and `circuit_mas_full` both produced **identical** results (`harmful = 0.2602`, `task_accuracy = 0.4576`, **implied `omission_rate = 0.2822`**) due to strict dominance of `BLOCK` and FIFO budget exhaustion.

### Corrected v2 (`results/v2_corrected/baselines_summary.csv` — validation-calibrated `lambda_cost = 0.6`, `lambda_o = 0.5`)

| Controller | Harmful Rate | Omission Rate | Task Accuracy | Total Loss | Loss CVaR (0.90) | Cost | False-Block Rate | Holm-Bonferroni `p` (loss vs. none) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_intervention` | 0.3498 | 0.0000 | 0.6502 | 0.3498 | 0.6500 | 0.000 | 0.000 | 1.0 |
| `random_blocking` | 0.3532 | 0.0028 | 0.6440 | 0.3546 | 0.5521 | 1.799 | 0.659 | 0.910 |
| `majority_voting` | 0.3498 | 0.0000 | 0.6502 | 0.3498 | 0.6500 | 0.000 | 0.000 | 1.0 |
| `independent_verification` | 0.3302 | 0.0000 | 0.6698 | 0.3302 | 0.5584 | 1.500 | 0.000 | `2.84e-4` |
| `fixed_threshold` | 0.3206 | 0.0000 | 0.6794 | 0.3206 | 0.5515 | 1.800 | 0.638 | `4.53e-5` |
| `greedy_risk_aware` | 0.3092 | 0.0000 | 0.6908 | 0.3092 | **0.5397** | 1.755 | 0.629 | `1.47e-10` |
| `circuit_mas_full` | **0.2980** | **0.0000** | **0.7020** | **0.2980** | 0.5557 | 1.760 | 0.733 | **`1.17e-16`** |

- **Calibration (test `no_intervention` logs):** `graph_model` Brier = `0.2264`, ECE = `0.0079` vs. `dependence_estimator` Brier = `0.2367`, ECE = `0.0835`.
- **Key improvement & trade-off:** Eliminating the omission loophole removed silent dropping (`omission_rate = 0.0000`), lifted `circuit_mas_full` accuracy from `0.4576` → **`0.7020`** (`+5.18 pp` over `no_intervention`, `+2.26 pp` over `fixed_threshold`), and broke the artificial tie with `greedy_risk_aware` (`0.6908` vs. `0.7020`). However, **while `circuit_mas_full` achieves lower mean `total_decision_loss` (`0.2980` vs. `0.3092`), it exhibits higher tail risk (`decision_loss_cvar = 0.5557` vs. `0.5397`) than `greedy_risk_aware`**.
- **Hyperparameter split:** The `lambda_cost = 0.6` value used in the baseline table was selected strictly on the disjoint validation seed (`val_seed`), separate from `train_seed` and the evaluation `seed`.

## 4. Ablation Study (500 paired episodes, uncalibrated `lambda_cost = 0.20`)

| Variant | Harmful Rate | Omission Rate | Task Accuracy | Total Loss | Cost |
| --- | :---: | :---: | :---: | :---: | :---: |
| `full_circuit_mas` | 0.3248 | 0.0000 | 0.6752 | 0.3248 | 1.787 |
| `no_provenance` | 0.3256 | 0.0000 | 0.6744 | 0.3256 | 1.781 |
| `no_dependence_blend` | 0.3262 | 0.0000 | 0.6738 | 0.3262 | 1.760 |
| `no_graph_features` | 0.3234 | 0.0000 | 0.6766 | 0.3234 | 1.800 |
| `no_budget_shadow_price` | 0.3234 | 0.0000 | 0.6766 | 0.3234 | 1.800 |

- **Honest observation:** At the uncalibrated default `lambda_cost = 0.20`, all variants cluster tightly around `0.3234–0.3262`. **Individual component-level contributions (provenance, dependence blend, graph features, budget shadow price) are not yet established by the current ablation results.** Re-running ablations across validation-calibrated `lambda_cost` values and stronger shift regimes is required before attributing gains to specific components.

## 5. Paired Counterfactual Edge-Level Effects ($\Delta_e = \mathbb{E}[Y \mid \text{allow}] - \mathbb{E}[Y \mid \text{block}]$, 200 paired episodes)

| Edge | $\Delta_{\text{harm}}$ | $\Delta_{\text{loss}}$ | Omission Rate | Interpretation |
| --- | :---: | :---: | :---: | --- |
| `researcher_a -> verifier` | **`+0.0535`** | **`+0.0535`** | 0.0000 | Blocking **reduces** harm |
| `researcher_b -> verifier` | **`+0.0565`** | **`+0.0565`** | 0.0000 | Blocking **reduces** harm |
| `researcher_a -> analyst` | `−0.0135` | `−0.0135` | 0.0000 | Blocking slightly hurts |
| `analyst -> verifier` | `−0.0220` | `−0.0220` | 0.0000 | Blocking hurts |
| `analyst -> executor` | `−0.0295` | `−0.0295` | 0.0000 | Blocking hurts |
| `researcher_b -> analyst` | `−0.0390` | `−0.0390` | 0.0000 | Blocking hurts |
| `verifier -> executor` | `−0.0465` | `−0.0465` | 0.0000 | Blocking hurts |

**Causal finding:** Direct `researcher -> verifier` echo pathways show a strong positive causal benefit when blocked (`+0.0535` to `+0.0565`), whereas blocking synthesis or final execution pathways (`analyst`, `executor`) increases downstream decision loss.

## 6. Pareto & Equal-Budget Sweeps (`results/v2_corrected/`)

- **Pareto (`pareto_sweep.csv` — exploratory sensitivity analysis only, not used for test-set hyperparameter selection):** At `lambda_omission = 1.0, lambda_cost = 0.5`, `total_loss` drops to **`0.2867`** (`task_accuracy = 0.7133`, `cost = 1.642`). At `lambda_omission = 0.25, lambda_cost = 0.5`, omissions appear (`0.128`), raising total loss to `0.3627`.
- **Novelty note:** These controlled-simulation results do not establish patentability or general superiority outside the tested simulator; formal prior-art comparison and real multi-agent evaluations remain pending.
- **Equal Budget (`equal_budget_sweep.csv`):** Loss decreases monotonically with budget: `0.6 -> 0.3360`, `1.2 -> 0.3333`, `1.8 -> 0.3247`, `3.0 -> 0.2980` with `omission_rate = 0.0000` across all budgets.
