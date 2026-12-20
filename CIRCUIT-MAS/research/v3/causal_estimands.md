# Causal Estimands — CIRCUIT-MAS V3-C

## 1. Primary Estimand

For a directed communication edge $e = (u, v)$, intervention action $a \in \{\text{block}, \text{verify}, \text{reroute}\}$, and pre-intervention observable context $x$:

$$\Delta_e(a \mid x) = \mathbb{E}\!\left[L_{\text{total}} \mid do(e = \text{allow}), x\right] - \mathbb{E}\!\left[L_{\text{total}} \mid do(e = a), x\right]$$

- **Positive $\Delta_e(a \mid x) > 0$:** Intervening on edge $e$ with action $a$ **reduces** total decision loss ($L_{\text{harm}} + \lambda_o L_{\text{omission}}$).
- **Negative $\Delta_e(a \mid x) < 0$:** Intervening **increases** total decision loss (e.g., removing helpful evidence).

## 2. Scope of the Intervention

- **Unit:** All messages traversing the target edge $e = (u, v)$ across all claims within a single episode.
- **Action semantics:** `block` drops delivery; `verify` drops detected errors with $(p_{\text{det}}, p_{\text{fp}})$ and triggers simulator-only recovery when configured; `reroute` redirects through `verifier` with correction probability $p_{\text{reroute}}$.
- **Cost accounting:** Primary estimand measures decision loss `L_total`; intervention cost is recorded separately (`cost_block`, `cost_verify`, `cost_reroute`) so downstream controllers can weigh benefit vs. cost explicitly.
- **Missing opportunities:** If edge $e$ receives zero messages during an episode, the sample is flagged `opportunity_exists = False` with $\Delta_e = 0$ and excluded from training.

## 3. Distinction Between Learning Tasks

1. **Claim-error prediction:** $P(\text{err}_m = 1 \mid \text{obs}_m)$ — asks whether a message is wrong.
2. **Risky-edge prediction:** Which edge carries the most errors.
3. **Causal intervention-effect estimation:** $\Delta_e(a \mid x)$ — asks whether intervening on $e$ with action $a$ actually lowers *downstream* decision loss given alternative/redundant pathways.

## 4. Limitations & Interference

- **Network interference (SUTVA):** Edge-level $\Delta_e(a)$ is a marginal effect holding other edges at `allow`; simultaneous interventions on redundant edges are non-additive.
- **Simulated vs. real causal effects:** Effects are exact with respect to the simulator's structural equations, not necessarily real LLM agent systems.
