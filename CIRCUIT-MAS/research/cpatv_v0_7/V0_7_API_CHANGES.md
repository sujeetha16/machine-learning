# CIRCUIT-MAS v0.7 — API Changes

Added to `backend/api/main.py` and `backend/schemas/api_models.py`:
- `GET /api/claims/{claim_id}/propagation` — Returns Causal Propagation Lab trace (`build_causal_propagation_view`).
- `GET /api/claims/{claim_id}/counterfactuals` — Returns 5-strategy comparison (`build_counterfactual_strategies`).
- `POST /api/command` — Accepts `CommandRequest(command)` and returns `CommandResponse` (`execute_observatory_command`).
- Updated `WorkspaceManager._build_3d_graph()` to assign deterministic 4-layer coordinates (`x = -7.5, -2.5, 2.5, 7.5`).
