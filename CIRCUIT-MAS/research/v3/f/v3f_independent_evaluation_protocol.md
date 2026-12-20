# V3-F Independent Evaluation Protocol — CIRCUIT-MAS

## 1. Falsifiable Research Hypotheses (Unproven Until Tested)
- **H1:** `edge × topology` interaction causal estimators achieve significantly lower MAE and higher rank correlation than additive linear and heuristic baselines across both static and shifted topologies.
- **H2:** Under unseen topology shifts, topology-aware causal controllers achieve lower total decision loss than static risk-threshold and V2 heuristic controllers at equal intervention budgets.
- **H3:** Omission-aware cost calibration prevents silent-omission gaming and reduces harmful decisions without degrading task accuracy.
- **H4:** Properly calibrated online feedback (requiring ≥2–3 anomalous observations before alarming) improves adaptation under sudden agent/source reliability shifts without worsening `CVaR 0.90`.

## 2. Standard Baselines & Metrics
- **Baselines:** `no_intervention`, `random_intervention`, `independent_verification`, `fixed_threshold`, `v2_greedy_risk_aware`, `v2_circuit_mas_full`, `v3_causal_no_ewma`, and a recalibrated `v3_causal_ewma`.
- **Metrics:** `total_decision_loss`, `harmful_action_rate`, `omission_rate`, `task_accuracy`, `CVaR 0.90` & `CVaR 0.95` (with bootstrap CIs), `intervention_cost`, `false_block_rate` (reporting **N/A** when `blocks == 0`), `MAE`/`RMSE`/Spearman $\rho$/sign accuracy, `PI90` coverage, and runtime latency.

## 3. Splits, Power & Statistical Rigor
- **Disjoint splits:** Separate `train_seed`, `val_seed`, and **5 independent test seeds** (to verify seed robustness).
- **Sample-size requirement (from V3-F power calculation):**
  - Use **`n ≥ 500` paired episodes/scenario** to detect `delta = 0.020` at 80% power (`Bonferroni α = 0.05/6`, mean SD `0.1215`).
  - Use **`n ≥ 800` paired episodes/scenario** to detect `delta = 0.015`.
- **Statistical tests:** Paired t-test, Wilcoxon signed-rank, 95% CIs, Holm-Bonferroni correction across scenarios and controller pairs.
- **External validation requirement:** Evaluate on at least one **real multi-agent LLM trace dataset** (with noisy/incomplete provenance) before making real-world generalization claims.
