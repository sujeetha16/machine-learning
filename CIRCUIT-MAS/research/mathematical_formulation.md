# Mathematical Formulation — CIRCUIT-MAS

## 1. Temporal Information-Flow Graph

At discrete communication step $t \in \{0, \dots, T-1\}$, the multi-agent network is a directed graph:

$$G_t = (V, E_t)$$

where $V = \{\text{planner}, \text{researcher\_a}, \text{researcher\_b}, \text{analyst}, \text{verifier}, \text{executor}\}$ and $E_t \subseteq V \times V$ is the set of active communication edges at step $t$.

Each message $m_i$ transmitted along edge $e = (u, v) \in E_t$ carries:
- Observable metadata (`AgentObservation`): `message_id`, `claim_id`, `sender_id`, `receiver_id`, `source_id` (source family), `parent_message_id`, `step`, `verification_status`.
- Hidden evaluation state (`GroundTruthRecord`): `is_correct` $\in \{0, 1\}$.

## 2. Error & Dependence Model

Let $S_f \in \{0, 1\}$ denote whether evidence-source family $f$ provides an erroneous signal ($P(S_f = 0) = p_f$). Let agent $a$'s intrinsic error probability at step $t$ be $p_{a,t} = \text{clip}(p_a + \delta \cdot t, 0, 1)$.

- **Originating claim correctness** (with shared-source strength $\rho \in [0, 1]$):
  $$P(\text{err}_m = 1 \mid f, a, t) = \rho \cdot \mathbb{I}[S_f = 0] + (1 - \rho) \cdot \mathbb{I}[\text{agent\_err}_{a,t} = 1]$$
  (sampled stochastically via a mixture with weight $\rho$ on the shared source outcome and $1 - \rho$ on an independent agent draw).
- **Cascading propagation:** When agent $v$ forwards or transforms a parent message $m_p$ from sender $u$, with probability $c_{\text{copy}}$ it inherits $m_p$'s correctness state (subject to its own flip/error probability when transforming).
- **Adversarial injection:** With probability $p_{\text{adv}}$, a message is corrupted regardless of source quality.

Because multiple agents share the same $S_f$ and ancestor $m_p$, the covariance $\text{Cov}(\text{err}_{m_i}, \text{err}_{m_j}) > 0$ even when $m_i$ and $m_j$ appear on distinct paths.

## 3. Causal Intervention Estimand

Let $Y \in \{0, 1\}$ indicate a harmful final decision by the `Executor` ($Y = 1$ if the executor acts on an incorrect claim). For a candidate communication edge $e = (u, v)$ carrying message $m$:

$$\Delta_e = \mathbb{E}[Y \mid do(e = \text{allow})] - \mathbb{E}[Y \mid do(e = \text{block})]$$

In the simulator, true paired causal effects are estimated using **paired counterfactual forks** driven by identical `numpy.random.SeedSequence` streams (`sources`, `errors`, `topology`, `interventions`).

### Supported Interventions
- `allow`: pass message unaltered (cost $0$).
- `block`: drop message on edge $e$ (prevents propagation along $e$, may cause omission if no alternative path exists).
- `reroute`: forward through an alternate independent agent (e.g., `researcher_b` or `verifier`) before reaching the destination.
- `verify`: invoke an independent verifier with true-error detection probability $p_{\text{det}}$ and false-positive probability $p_{\text{fp}}$; detected errors are dropped/flagged.
- `quarantine`: hold suspicious message on the pathway for isolated inspection.
- `escalate`: escalate uncertain claim for human review (highest cost, near-zero residual error).

## 4. Adaptive Risk-Aware Controller Objective

Given a trade-off multiplier $\lambda \ge 0$, the greedy single-edge rule selects:

$$e^* = \arg\max_{e \in \mathcal{A}_t} \left[ \widehat{\Delta}_e - \lambda \cdot \text{Cost}(e) \right]$$

For budgeted episodes with resource limit $B$, the optimization controller maximizes expected risk reduction subject to:

$$\sum_{t=0}^{T-1} \sum_{e \in E_t} \text{Cost}(a_{e,t}) \le B$$

and evaluates tail risk via empirical Conditional Value at Risk ($\text{CVaR}_\alpha$) of episode loss $L = \sum_c Y_c + \lambda \sum c_{\text{int}}$.

## 5. Key Mathematical Assumptions & Limitations

1. **Non-additivity (SUTVA violation):** $\Delta_{\{e_1, e_2\}} \neq \Delta_{e_1} + \Delta_{e_2}$ when redundant paths carry the same claim.
2. **Observational vs. causal gap:** During deployment, controllers observe only one realized branch; $\widehat{\Delta}_e$ is an estimate based on learned risk features and provenance, not a guaranteed unbiased causal effect under unmeasured confounding.
3. **Provenance completeness:** Initial experiments assume accurate `source_id` and `parent_message_id` tags; noisy/stripped provenance is deferred to later robustness phases.
