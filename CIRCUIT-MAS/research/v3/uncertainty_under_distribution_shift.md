# Uncertainty Under Distribution Shift — CIRCUIT-MAS V3-C.1

Using standardized L2 distance from the `in_distribution` training feature centroid (`p95 threshold = 7.008`):

| Scenario | Mean OOD Distance | OOD Flag Rate | Mean Abs Error (`block`) | Base PI90 Cov. | Conservative PI90 Cov. |
| --- | :---: | :---: | :---: | :---: | :---: |
| `in_distribution` | 4.5944 | 0.0514 | 0.0855 | 0.8914 | 0.8914 |
| `source_reliability_shift` | 4.5944 | 0.0514 | 0.0845 | 0.8986 | 0.8986 |
| `shared_source_dependence_shift` | 4.9003 | 0.0786 | 0.0881 | 0.8700 | 0.8800 |
| `agent_reliability_shift` | 4.5944 | 0.0514 | 0.0951 | 0.8300 | 0.8329 |
| `topology_shift` | 5.6278 | **0.1686** | 0.1186 | 0.7392 | 0.7579 |
| `combined_shift` | 5.7285 | **0.1715** | 0.1396 | 0.6023 | 0.6470 |

- **Correlation between OOD distance and absolute prediction error:** Spearman $\rho = +0.1689$.
- **Honest limitation:** OOD distance clearly detects structural topology shifts (**3.3× higher flag rate**), and conservative `1.35×` widening slightly improves coverage, **but nominal 90% coverage is not maintained under severe combined shift (`0.6470`)**.
