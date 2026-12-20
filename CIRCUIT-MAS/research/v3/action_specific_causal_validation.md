# Action-Specific Causal Validation — CIRCUIT-MAS V3-C.1

Full action-specific evaluations across all 6 scenarios for `block`, `verify`, and `reroute` are saved separately in:
- `CIRCUIT-MAS/results/v3/v3c_causal_validation.csv` (original V3-C, untouched)
- `CIRCUIT-MAS/results/v3/c1/v3c1_generalization_comparison.csv` (V3-C.1 with `label_std` per action)

**Key observations (`in_distribution`, `causal_ridge`):**
- `block`: MAE `0.0861`, $\rho = 0.5643$, Sign `0.8891`, Top-2 `1.000`, PI90 `0.8914`.
- `verify`: MAE `0.0646`, $\rho = 0.3085$, Sign `0.9000`, Top-2 `0.500`, PI90 `0.8843`.
- `reroute`: MAE `0.0783`, $\rho = 0.4636$, Sign `0.9067`, Top-2 `0.500`, PI90 `0.9014`.

All three actions exhibit meaningful effect variance and distinct optimal regularization strengths; pooling them hides structural differences.
