# V3-F Causal Validity Audit — CIRCUIT-MAS

## 1. Verified Strengths (Inside the Simulator)
- **Stateless CRN alignment:** `ExogenousNoiseTable` hashes `(base_seed, episode_idx, event_type, semantic_keys...)` with BLAKE2b-64. Verified in `tests/test_v3c_counterfactual.py` that altering branch message counts never shifts unrelated draws.
- **Exact branch isolation:** `CRNCounterfactualRunner.run_branch()` creates fresh local dicts/lists per branch (`allow`, `block`, `verify`, `reroute`), preventing mutable-state contamination.
- **Consistent estimand:** $\Delta_e(a \mid x) = L_{\text{total}}(\text{allow}) - L_{\text{total}}(a)$ uses identical corrected V2 loss definitions (`harm + lambda_o * omit`).
- **Zero label leakage:** Operational feature arrays contain no `is_correct`, `error_origin`, `agent_recovery_mult`, `loss_*`, or `delta_*` columns.

## 2. Structural Limitations
1. **Simulator vs. real-world causality:** All $\Delta_e(a \mid x)$ labels are **exact with respect to our simulator's structural equations**, not real LLM agents where hidden confounding, semantic paraphrasing, and non-binary reasoning occur.
2. **Interference (SUTVA violation):** Edge effects are measured marginally (one target edge intervened, all other edges `allow`). Simultaneous interventions on redundant paths are non-additive.
3. **Static offline feature aggregation vs. online step-local state:** V3-C/C.1/C.2 used episode-averaged edge stats from the `allow` branch; V3-E correctly switched to step-local `extract_step_local_dict(obs)`, which resolves temporal alignment for online decisions.
4. **Confounding by graph topology:** Real multi-agent systems may experience *unobserved* outages or undocumented API dependencies, violating the observability assumption of `StructuralOODDetector`.
