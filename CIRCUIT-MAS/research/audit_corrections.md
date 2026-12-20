# Audit Corrections Log — CIRCUIT-MAS

Historical pre-correction results remain preserved unmodified in `results/`. All post-correction outputs are written to `results/v2_corrected/`.

## Phase A — Metric Integrity Corrections
1. Added explicit `omission_rate` so `harmful_action_rate + omission_rate + task_accuracy = 1.0` holds exactly.
2. Added `total_decision_loss = harmful_action_rate + omission_cost_weight * omission_rate`.
3. Fixed `error_propagation_rate` in `simulator/propagation_engine.py` to check `outcome.delivered` before marking a claim as propagated.
4. Fixed `intervention_recall` unit mismatch by replacing it with two bounded metrics: `intervention_recall_message` (message-level / message-level) and `intervention_recall_claim` (claim-level / claim-level).
5. Separated `false_block_rate` (destructive drops) from `false_verification_rate` and `false_verify_drop_rate`.
6. Verified all invariants in `tests/test_corrected_metrics.py`.

## Phase B — GraphRiskModel Vectorization
1. Pre-folded `StandardScaler` (`mean`, `scale` with zero-variance guard `scale == 0 -> 1.0`) into `LogisticRegression` weights `(w_eff, b_eff)` inside `models/graph_model.py`.
2. Preserved `predict_error_prob_sklearn()` as an exact reference method.
3. Verified numerical equivalence within `1e-12` across all `(use_provenance, use_graph_features)` configurations in `tests/test_graph_model_vectorization.py`.

## Phase C — Decision-Theoretic Omission-Aware Control
1. Replaced the risk-only utility in `GreedyRiskAwareController` and `BudgetedOptimizationController` with the shared `compute_action_utilities()` function grounded in exact simulator transition probabilities (`p_det`, `p_fp`, `p_reroute`).
2. Added disjoint **train / validation / test** seed separation in `experiments/run_baselines.py` (`train_seed`, `val_seed`, test `seed`).
3. Switched Holm-Bonferroni paired tests in `run_baselines.py` to test `total_decision_loss` rather than omission-gameable `harmful_action_rate` alone.
