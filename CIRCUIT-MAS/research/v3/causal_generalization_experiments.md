# Causal Generalization Experiments — CIRCUIT-MAS V3-C.1

All outputs saved to `CIRCUIT-MAS/results/v3/c1/` (disjoint seeds: `train=7001`, `val=9001`, `test=1001`). Runtime: **185.35s**.

## Unseen `combined_shift` (`block` Action)
| Strategy | MAE | RMSE | Spearman $\rho$ | Sign Acc. | Top-2 Prec. | PI90 Cov. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_indist_base_feats` | 0.1355 | 0.1674 | −0.1164 | 0.4286 | 0.000 | 0.6225 |
| `B_indist_topo_feats` | 0.1396 | 0.1711 | −0.1046 | 0.4286 | 0.000 | 0.6023 |
| `C_mixed_nontopo_base_feats` | 0.1356 | 0.1672 | −0.1261 | 0.4286 | 0.000 | 0.6614 |
| `D_loo_no_combined_topo_feats` | 0.1282 | 0.1619 | −0.1325 | **0.6359** | 0.000 | 0.6816 |
| `E_all_mixed_topo_feats` | **0.1128** | **0.1446** | −0.0847 | **0.6406** | 0.000 | **0.8012** |

## `topology_shift` (`block` Action)
| Strategy | MAE | RMSE | Spearman $\rho$ | Sign Acc. | Top-2 Prec. | PI90 Cov. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_indist_base_feats` | 0.1135 | 0.1422 | −0.0063 | 0.5424 | 0.000 | 0.7378 |
| `B_indist_topo_feats` | 0.1186 | 0.1493 | 0.0023 | 0.5296 | 0.000 | 0.7392 |
| `C_mixed_nontopo_base_feats` | 0.1136 | 0.1421 | −0.0175 | 0.5424 | 0.000 | 0.7666 |
| `D_loo_no_combined_topo_feats` | 0.0929 | 0.1200 | **0.0253** | **0.7661** | 0.000 | 0.8458 |
| `E_all_mixed_topo_feats` | **0.0905** | **0.1181** | 0.0031 | **0.7841** | 0.000 | **0.8746** |

Mixed-regime training substantially improves MAE, sign accuracy (`+20–24 pp`), and coverage, while ranking (`rho`, `Top-2`) remains near zero for additive linear models under sign-reversing topology shifts.
