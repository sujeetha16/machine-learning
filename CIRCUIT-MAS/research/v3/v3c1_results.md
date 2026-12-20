# V3-C.1 Results Summary — CIRCUIT-MAS

1. **Failure Cause Established:** The V3-C topology-shift failure is genuine **causal sign reversal** (`researcher_a->verifier`: `+0.085 → −0.085`; `researcher_b->verifier`: `+0.065 → −0.082`), not a code or leakage bug.
2. **Mixed-Regime Training Helps Error & Sign Accuracy:** Leave-one-out Strategy D improves unseen `combined_shift` `block` sign accuracy from `0.4286` → **`0.6359`** and MAE from `0.1355` → **`0.1282`** (Strategy E: `0.1128`, PI90 `0.8012`).
3. **Additive Linear Models Cannot Flip Edge Signs:** Even with 27 extended features, Spearman $\rho$ remains near zero under `topology_shift` (`0.0253`) and `combined_shift` (`−0.0847`). **Edge × topology interaction terms or a nonlinear estimator (e.g., Ridge with interactions / tree model)** are justified before trusting causal rankings inside V3-D.
4. **OOD Shift Detection Works; Coverage Still Degrades:** Flag rate jumps `3.3×` on topology/combined shifts, but coverage still drops to `0.6470` on `combined_shift`.
5. **Files Preserved:** All V2 and original V3-C outputs are untouched; V3-C.1 outputs live in `CIRCUIT-MAS/results/v3/c1/`.
