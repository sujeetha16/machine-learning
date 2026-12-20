# Literature Review Framework — CIRCUIT-MAS

> **Integrity Note:** This repository intentionally avoids fabricating citations. Specific paper titles, authors, DOIs, and patent numbers should be added only after direct verification against primary sources (e.g., arXiv, OpenAlex, ACL/NeurIPS/ICML proceedings, Google Patents).

## Research Threads to Survey & Compare

1. **Multi-Agent LLM Reliability & Error Propagation**
   - Multi-agent debate, majority voting, and failure modes under correlated/cascading hallucinations.
   - Comparison axis: *Assumes independent agent errors vs. models shared-source dependence.*

2. **Causal Inference & Intervention in Dynamic Graphs**
   - Structural causal models (SCMs), `do`-calculus on DAGs, counterfactual estimation under interference/network spillover.
   - Comparison axis: *Observational correlation vs. paired counterfactual intervention risk reduction ($\Delta_e$).*

3. **Information Provenance & Lineage Tracking**
   - Data/claim lineage DAGs, source-credibility estimation, copy detection, Bayesian truth discovery under correlated sources.
   - Comparison axis: *Node-level trust scoring vs. claim-level provenance-aware edge intervention.*

4. **Selective Verification, Conformal Risk Control & Resource-Constrained Control**
   - Budgeted verification, risk-coverage trade-offs, CVaR-constrained optimization, abstention/escalation policies.
   - Comparison axis: *Static thresholds vs. adaptive edge-level expected risk reduction per unit cost.*

## Prior-Art Comparison Matrix (Template — Populate with Verified Sources)

| Work / Patent (Verified Ref) | Year | Venue / Office | Provenance Tracking | Correlated-Error Model | Edge-Level Causal Intervention | Budget / CVaR Control | Key Gap vs. CIRCUIT-MAS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *TBD — verify via OpenAlex / arXiv* | — | — | — | — | — | — | — |
| **CIRCUIT-MAS (Proposed, Unverified)** | 2026 | Prototype | Yes (DAG lineage) | Yes (source-family + cascade) | Yes (paired $\Delta_e$ target) | Yes (budget + CVaR eval) | Pending empirical & prior-art validation |
