# CPATV v0.1 — Research Specification

**Project:** CIRCUIT-MAS (Causal Information-Flow Risk Control for Multi-Agent AI Systems)  
**Subsystem:** CPATV v0.1  
**Scope:** Mathematical and Algorithmic Specification of the First Engineering Sprint Vertical Slice

---

## 1. Research Motivation

Historical CIRCUIT-MAS studies (V1–V4 and MP26–MP54-V2) established two core insights in controlled simulation environments:
1. Unconditional blocking (`BLOCK_BUNDLE`) under calibrated decision thresholds faces a tight cost-risk trade-off and requires careful accounting of omission vs. intervention costs.
2. Multi-agent systems suffer from **correlated failure** when multiple claims or verifiers share an upstream origin family (the "echo-chamber" or shared-source dependence problem), which naive independence assumptions fail to discount.

CPATV v0.1 operationalizes these lessons into a software architecture with four explicit separation boundaries:
- **Cryptographic Identity** (`AgentRegistry`) vs. **Epistemic Reliability** (`ProvenanceGraph` + `VerificationAllocator`).
- **Claim-Level Provenance** (`DERIVED_FROM`, `INHERITED_FROM`, `SUPPORTS`, `CONTRADICTS`, `VERIFIES`) vs. **Origin-Family Independence**.

---

## 2. Formal Graph and Provenance Model

Let $G = (V, E)$ be the typed provenance graph where $V = V_{\text{ev}} \cup V_{\text{cl}}$ partitions evidence nodes and claim nodes, and each edge $e = (u, v, \tau) \in E$ has type $\tau \in \{\text{DERIVED\_FROM}, \text{INHERITED\_FROM}, \text{SUPPORTS}, \text{CONTRADICTS}, \text{VERIFIES}\}$.

- **DAG Invariant**: The subgraph induced by $\{\text{DERIVED\_FROM}, \text{INHERITED\_FROM}\}$ must be acyclic.
- **Non-Circular Verification Invariant**: A `VERIFIES` edge $(u, v)$ must satisfy $u \neq v$ and cannot close a directed verification cycle.
- **Origin Families**: For a claim $c \in V_{\text{cl}}$, its origin-family set $\mathcal{O}(c)$ is the set of `origin_id` values across all upstream evidence nodes reachable from $c$. Two claims $c_1, c_2$ exhibit **shared-source dependence** whenever $\mathcal{O}(c_1) \cap \mathcal{O}(c_2) \neq \emptyset$.

---

## 3. Propagation-Aware Value-of-Information (VOI) Allocation

Given a claim $c$ with prior belief $b_0 \in [0, 1]$, risk $r_0 = 1 - b_0$, omission-equivalent threshold $\omega_{\text{eff}} \in (0, 1)$ (default $0.65$), downstream reachable claim count $d(c)$, and base `downstream_impact` $I_c > 0$:

1. **Impact Weight**:
   $$W(c) = I_c \cdot \bigl(1 + 0.25 \cdot d(c)\bigr)$$
2. **Origin-Independent Verifier Pool**:
   $$\mathcal{V}_{\text{ind}}(c) = \{ v \in \mathcal{V} \mid \text{origin\_family}(v) \notin \mathcal{O}(c) \}$$
3. **Bayesian Posterior & Net VOI**:
   Using `compute_likelihood_ratio` and `propagate_posterior` from `claim_level_mode_a_multi_action.bayesian_verification`:
   - Let $b_{\text{pass}}, b_{\text{fail}}$ be the Bayesian posteriors under `VerificationOutcome.PASS` and `VerificationOutcome.FAIL` for verifier $v = (\text{sens}, \text{fpr}, \text{cost})$.
   - Let $p_{\text{pass}} = b_0 \cdot \text{sens} + (1 - b_0) \cdot \text{fpr}$.
   - Baseline expected loss without verification: $L_{\text{no\_ver}} = \min(r_0, \omega_{\text{eff}})$.
   - Expected post-verification loss: $L_{S2}(v) = p_{\text{pass}} \min(1 - b_{\text{pass}}, \omega_{\text{eff}}) + (1 - p_{\text{pass}}) \min(1 - b_{\text{fail}}, \omega_{\text{eff}})$.
   - Net impact-weighted VOI:
     $$\text{NetVOI}(c, v) = \bigl(L_{\text{no\_ver}} - L_{S2}(v)\bigr) \cdot W(c) - \text{cost}(v)$$
4. **Budgeted Greedy Selection with Origin Diversity**:
   Verifiers with $\text{NetVOI}(c, v) > 0$ (or any independent verifier when contradictions exist) are ranked by $\text{NetVOI}(c, v) / \max(\text{cost}(v), 10^{-6})$ and selected greedily within `available_budget` while enforcing distinct `origin_family` among all selected verifiers.

---

## 4. Policy Decision Rules

- **Missing Evidence** ($\mathcal{O}(c) = \emptyset$ and no independent verifier selected) $\rightarrow$ `REQUEST_EVIDENCE`.
- **Contradictions Present** ($\text{contradictions}(c) > 0$):
  - If no independent verifier can be allocated $\rightarrow$ `ABSTAIN` (or `QUARANTINE` when unresolvable).
  - If independent verifier(s) allocated $\rightarrow$ `VERIFY` to adjudicate.
- **Positive Net VOI with Selected Verifiers** $\rightarrow$ `VERIFY`.
- **Otherwise** $\rightarrow$ `ALLOW` (low-risk or insufficient VOI relative to verification cost).

---

## 5. Honest Scope and Limitations of v0.1

- CPATV v0.1 is a **single-process vertical slice** using in-memory registries/graphs and deterministic `MockAgentAdapter` turns.
- It does **not** yet include live LLM SDK transports (gated behind `OptInExternalProviderStub`), persistent storage, or online empirical reliability updating across episodes.
- No large-scale simulation or empirical performance claim is made for v0.1; only unit/integration correctness is verified.
