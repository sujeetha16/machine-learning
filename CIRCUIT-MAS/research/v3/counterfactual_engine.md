# Counterfactual Engine & Exogenous Randomness — CIRCUIT-MAS V3-C

## 1. Inventory of Simulator Stochasticity

Every stochastic draw in the simulator is categorized and mapped to an independent semantic key in `simulator/exogenous_noise.py`:

| Subsystem | Stochastic Event | Semantic Key |
| --- | --- | --- |
| Source reliability | `source_ok` | `(seed, ep, "source_ok", regime_tag, claim_id, source_id)` |
| Source assignment | `source_assign` | `(seed, ep, "source_assign", claim_id, slot)` |
| Shared-source choice | `source_share` | `(seed, ep, "source_share", claim_id)` |
| Initial claim errors | `init_agent_err`, `init_shared_mix`, `init_adv` | `(seed, ep, event, claim_id, agent_id)` |
| Propagation errors | `prop_adv`, `prop_corr`, `prop_copy`, `prop_recv_err` | `(seed, ep, event, step, claim_id, sender, receiver)` |
| Interventions | `verify_out`, `reroute_out` | `(seed, ep, event, step, claim_id, sender, receiver)` |
| Dynamic topology | `topo_edge`, `topo_drop` | `(seed, ep, event, step, sender, receiver)` |

## 2. How True CRN Alignment Is Achieved

Each call to `ExogenousNoiseTable` hashes `(base_seed, episode_idx, event_type, semantic_identifiers...)` with **BLAKE2b-64** and divides by $2^{64}$ to produce a deterministic $U \in [0, 1)$.

- **No sequential RNG cursor:** Dropping or blocking a message on one edge cannot shift the random draw assigned to any other claim, step, or edge.
- **No shared mutable state:** `CRNCounterfactualRunner.run_branch()` allocates fresh local dicts and lists for every branch (`allow`, `block`, `verify`, `reroute`).
- **Scope note:** Simulator-defined CRN counterfactuals guarantee exact alignment inside the stochastic simulator; they do **not** establish real-world causal validity under unmeasured confounding.
