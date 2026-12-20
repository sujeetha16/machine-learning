# Dynamic Multi-Agent Environment Model — CIRCUIT-MAS V3-B

## 1. Purpose & Backward Compatibility

V3-B extends the six-agent simulator with deterministic, configurable dynamic regimes via `simulator/dynamic_config.py` (`DynamicScenarioConfig`). When `dynamic_scenario.enabled` is `false` (or omitted), the propagation engine executes the exact V2 code path without altering random draws or outputs.

## 2. State-Transition Definitions

### A. Agent Reliability Dynamics (`DynamicReliabilitySchedule`)
For agent $a \in V$ at step $t \in \{0, \dots, T-1\}$:

$$p_{a,t} = \text{clip}\!\Big(\big(p_a^{(0)} + d_a \cdot t + \delta_a \cdot \mathbb{I}[t \ge t_{\text{shift}}]\big) \cdot r_{a,t},\; 0.01,\; 0.95\Big)$$

where:
- $d_a$ is the agent-specific or global gradual drift per step,
- $\delta_a$ is the sudden reliability shift magnitude for target agents at step $t_{\text{shift}}$,
- $r_{a,t} \in [0.1, 1.0]$ is the simulator-only recovery multiplier updated multiplicatively by `verify_recovery_factor` when a `VERIFY` intervention occurs on a message from agent $a$.

### B. Evidence-Source & Dependence Dynamics (`DynamicSourceConfig`)
- **Shared-source probability:** Linearly interpolated between `shared_source_prob_start` and `shared_source_prob_end` across steps $0 \dots T-1$.
- **Source reliability shift:** At `source_shift_step`, source-family error probabilities switch to `source_shift_overrides` (clamped to `[0.01, 0.95]`).
- **Dependence strength shift:** `shared_source_strength` updates to `shared_source_strength_after` at `shared_source_strength_shift_step`.

### C. Topology, Corruption & Cost Dynamics (`DynamicTopologyConfig`)
At each step $t$, `apply_dynamic_topology_rules()` applies:
1. Step-indexed edge additions (`extra_edges_at_step[t]`), ignoring self-loops or unknown nodes.
2. Step-indexed edge removals (`remove_edges_at_step[t]`).
3. Temporary agent outages (`outage_agent` loses all incident edges during `outage_steps`).
4. Structural validity verification via `validate_graph_structure(G_t)`.
5. Per-edge corruption probability (`edge_corruption_probs`) and dynamic cost multiplier (`edge_cost_multipliers × (1 + step_cost_multiplier_per_step * t)`).

## 3. Distribution-Shift Configurations (`configs/v3/`)

| Config | Mechanism Activated |
| --- | --- |
| `in_distribution.yaml` | Dynamic mode disabled (V2 parity) |
| `source_reliability_shift.yaml` | `family_0` degrades (`0.08 → 0.48`), `family_1` improves (`0.25 → 0.10`) at step 2 |
| `shared_source_dependence_shift.yaml` | Shared-source probability ramps `0.15 → 0.90`; strength shifts `0.35 → 0.85` at step 2 |
| `topology_shift.yaml` | `researcher_b` outage at steps 3–4, shortcut `researcher_a -> executor` with 20% corruption, rising costs |
| `agent_reliability_shift.yaml` | Gradual drift + sudden `+0.28` shift on `researcher_a`/`analyst` at step 2 + verification recovery (`0.65`) |
| `combined_shift.yaml` | All shifts active simultaneously |

## 4. Anti-Leakage & Reproducibility

- Simulator-only states (`agent_recovery_mult`, `shift_delta`, `claim_source_correctness`, `is_correct`) are **never** placed in `AgentObservation`.
- All dynamic schedules are deterministic functions of `(config, step)`.
- **Limitation (deferred to V3-C):** While V3-B preserves per-subsystem `SeedSequence` streams, full pre-indexed common-random-number (CRN) noise tables ensuring invariance to divergent branching lengths are **not yet implemented** and belong to V3-C.
