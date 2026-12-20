# Topology-Aware Features — CIRCUIT-MAS V3-C.1

11 strictly pre-intervention, observable structural features were added in `TOPOLOGY_FEATURE_COLUMNS` (keeping original 16 `FEATURE_COLUMNS` intact):
- `sender_in_degree`, `sender_out_degree`, `receiver_in_degree`, `receiver_out_degree`
- `graph_num_edges`
- `shortcut_res_a_exec_exists`, `shortcut_res_b_exec_exists`, `res_b_verifier_exists`
- `outage_detected`
- `alt_paths_from_sender`, `shortest_path_receiver_exec`

Verified zero ground-truth or future-outcome leakage in `tests/test_v3c1_topology_generalization.py`.

**Mathematical limitation:** An *additive* linear model (`w_edge * edge + w_topo * shortcut`) can shift intercepts across topologies, **but cannot flip the sign of an edge's effect** (e.g., `researcher_a->verifier` from `+0.085` to `−0.085`) without interaction terms (`edge × shortcut`) or a nonlinear model.
