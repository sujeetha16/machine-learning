# Omission-Aware Controller Objective — CIRCUIT-MAS (v2 Corrected)

## 1. Deficiency in the v1 Utility Function

The v1 utility ($U(a) = c_a \Delta - \lambda \cdot \text{Cost}(a)$) assigned zero penalty to dropping valid messages. With v1 costs (`block=0.15`, `verify=0.30`, `reroute=0.22`), `BLOCK` strictly dominated `VERIFY` and `REROUTE` for **every** $\Delta \ge 0$ and $\lambda \ge 0$:

- $U(\text{BLOCK}) - U(\text{VERIFY}) = 0.10\Delta + 0.15\lambda > 0$
- $U(\text{BLOCK}) - U(\text{REROUTE}) = 0.25\Delta + 0.07\lambda > 0$

This caused both `greedy_risk_aware` and `circuit_mas_full` to exhaust the budget on identical FIFO `BLOCK` decisions, silently omitting 28.22% of claims.

## 2. v2 Decision-Theoretic Formulation

Given calibrated error probability $p = P(\text{incorrect} \mid \text{obs})$, valid probability $q = 1 - p$, structural downstream weight $w_{\text{path}}$, omission cost weight $\lambda_o$, and intervention cost multiplier $\lambda_i$, each action's expected net utility **relative to `ALLOW`** is derived directly from its actual simulator transition probabilities:

| Action $a$ | Expected Harm Reduction | Expected Omission Loss Induced | Cost Term |
| --- | :---: | :---: | :---: |
| `ALLOW` | $0$ | $0$ | $0$ |
| `BLOCK` | $p \cdot w_{\text{path}}$ | $\lambda_o \cdot q \cdot w_{\text{path}}$ | $\lambda_i c_{\text{block}}$ |
| `VERIFY` | $p \cdot p_{\text{det}} \cdot w_{\text{path}}$ | $\lambda_o \cdot q \cdot p_{\text{fp}} \cdot w_{\text{path}}$ | $\lambda_i c_{\text{verify}}$ |
| `REROUTE` | $p \cdot p_{\text{reroute}} \cdot w_{\text{path}}$ | $0$ | $\lambda_i c_{\text{reroute}}$ |
| `ESCALATE` | $p \cdot w_{\text{path}}$ | $0$ | $\lambda_i c_{\text{escalate}}$ |

No arbitrary favoring weights are introduced:
- $p_{\text{det}} = 0.80$, $p_{\text{fp}} = 0.08$, and $p_{\text{reroute}} = 0.60$ match `simulator/intervention_engine.py` and `simulator/propagation_engine.py`.
- `BudgetedOptimizationController` modulates $\lambda_i$ with a smooth budget shadow price as remaining episode budget shrinks.
- `lambda_cost` is calibrated strictly on a **disjoint validation seed** (`val_seed`), separate from both `train_seed` and test `seed`.
