# Counterfactual Dataset Design — CIRCUIT-MAS V3-C

## 1. Split Separation (Zero Leakage)

| Split | Seed | Scenarios | Purpose |
| --- | :---: | --- | --- |
| `train` | `7001` | `in_distribution` (120 episodes) | Fit estimators |
| `val` | `9001` | `in_distribution` (60 episodes) | Select regularization `alpha` and residual quantile $q_{0.90}$ |
| `test` | `1001` | All 6 V3-B shift scenarios (100 episodes each) | Final held-out evaluation |

Verified by `check_split_disjointness()` asserting zero overlap of `(seed, episode_idx)` pairs across splits.

## 2. Feature & Label Separation

- **Observable features (`FEATURE_COLUMNS` — 16 features):** `edge_hits`, `mean_step`, `mean_depth`, `mean_shared_source_agents`, `mean_agreeing_messages`, `mean_distinct_sources`, `mean_path_risk_degree`, edge role one-hots (`receiver_is_executor`, `receiver_is_verifier`, `sender_is_*`), and source-family fractions (`src_frac_family_0/1/2`).
- **Strictly excluded:** `is_correct`, `error_origin`, `agent_recovery_mult`, `loss_*`, `delta_*`, and any post-intervention outcome.
- **Ground-truth labels (`LABEL_COLUMNS`):** `delta_block`, `delta_verify`, `delta_reroute` (stored strictly for training and evaluation).
