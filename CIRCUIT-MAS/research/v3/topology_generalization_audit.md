# Topology Generalization Audit — CIRCUIT-MAS V3-C.1

## Root-Cause Determination

The V3-C failure under `topology_shift` and `combined_shift` is **not an implementation or leakage bug**. It is a genuine **causal sign reversal** induced by adding a corrupted shortcut (`researcher_a -> executor`, 20% corruption) and temporary `researcher_b` outage (steps 3–4).

| Edge | `in_distribution` $\Delta_{\text{block}}$ | `topology_shift` $\Delta_{\text{block}}$ | `combined_shift` $\Delta_{\text{block}}$ |
| --- | :---: | :---: | :---: |
| `researcher_a -> verifier` | **`+0.0850`** | **`−0.0850`** | **`−0.0550`** |
| `researcher_b -> verifier` | **`+0.0650`** | **`−0.0816`** | **`−0.0921`** |
| `analyst -> executor` | `−0.0950` | `−0.0450` | `+0.0200` |
| `analyst -> verifier` | `−0.0850` | `−0.0475` | `+0.0050` |
| `verifier -> executor` | `−0.1500` | `−0.0975` | `−0.0600` |

In `in_distribution`, `researcher -> verifier` acts as a redundant echo shortcut (blocking helps). Under `topology_shift`, those same edges become essential verification pathways (blocking hurts). Because the original V3-C feature set had no shortcut/outage/degree indicators, `mean_path_risk_degree` stayed identically `1.0` across all three scenarios.
