# CIRCUIT-MAS v0.7 — Observatory Architecture

**Project:** CIRCUIT-MAS — Autonomous Intelligence Observatory  
**Stack:** Python CPATV v0.1/v0.2 + FastAPI (`backend/`) + React/TypeScript/Vite/Three.js (`frontend/`)

## 1. Layered Architecture
1. **Authoritative CPATV Engine (`cpatv/`)**: Unmodified `AgentRegistry`, `ProvenanceGraph`, `EvidenceDependencyGraph`, `CorrelatedEvidenceAnalyzer`, `PropagationAwareVerificationAllocator`, `CPATVController`, `MockAgentAdapter`, and `EventLogger`.
2. **Observatory Backend (`backend/`)**:
   - `backend/services/workspace_manager.py`: Computes deterministic 4-layer 3D spatial coordinates (`Agents` at `x=-7.5`, `Claims` at `x=-2.5`, `Evidence` at `x=2.5`, `Verifiers` at `x=7.5`) and serializes live state.
   - `backend/services/observatory_service.py`: Provides `build_causal_propagation_view`, `build_counterfactual_strategies`, and `execute_observatory_command`.
   - `backend/api/main.py`: FastAPI REST endpoints with Pydantic v2 validation.
3. **Observatory Frontend (`frontend/src/`)**:
   - `scenes/NeuralNexusScene.tsx`: WebGL Three.js / React Three Fiber 3D scene + 2D structured SVG fallback.
   - `components/CausalPropagationLab.tsx`, `CounterfactualWorkbench.tsx`, `InvestigationTimeline.tsx`, `Workspaces.tsx`.
   - `panels/HolographicInspector.tsx`: Contextual entity inspector including related audit events.
