# Causal Effect Estimation — CIRCUIT-MAS V3-C

## 1. Estimators Implemented (`models/causal_effect_estimator.py`)

1. **`MeanEffectBaseline`:** Constant training-set mean $\bar{\Delta}_a$ per action.
2. **`ClaimErrorProbBaseline`:** Observable risk proxy combining shared-source count and `family_1` fraction, linearly scaled per action on training data.
3. **`V2HeuristicBaseline`:** V2-style structural `path_risk_degree` exposure score, scaled per action on training data.
4. **`ActionSpecificLinearEstimator(model_type="ridge")`:** Separate `StandardScaler + Ridge` model per action (`block`, `verify`, `reroute`); `alpha` chosen strictly on `val_df`.
5. **`ActionSpecificLinearEstimator(model_type="lasso")`:** Separate `StandardScaler + Lasso` model per action; `alpha` chosen strictly on `val_df`.

## 2. Evaluation Metrics

- **Error metrics:** `MAE`, `RMSE` (lower is better).
- **Ranking / targeting metrics:** Spearman rank correlation $\rho$, `sign_accuracy`, `top2_precision`, `top2_recall` (higher is better).
- **Uncertainty coverage:** `pi90_coverage` — fraction of test residuals within the validation-calibrated 90th percentile absolute residual quantile $q_{0.90}$.
- **Explicit caveat:** High correlation alone does not guarantee calibration; both `MAE/RMSE` and empirical `pi90_coverage` are reported across every shift regime.
