# CIRCUIT-MAS v0.8 — Architecture Specification
- **Core Engine (`cpatv/verification_engine.py`)**: `VerificationExecutionEngine` + 5 `LocalVerificationAdapter` implementations (`evidence_integrity_v1`, `provenance_consistency_v1`, `contradiction_inspection_v1`, `evidence_completeness_v1`, `cross_source_dependency_v1`).
- **Persistence (`backend/services/audit_store.py`)**: Workspace-isolated `SQLiteAuditStore` persisting executions, findings, lifecycle transitions, and audit events.
- **API & Spatial Frontend (`backend/api/main.py`, `frontend/src/`)**: Restores/preserves v0.1–v0.7 and adds `/api/verifications/*`, `/api/audit/persistent`, `VerificationOperations.tsx`, and lifecycle-encoded 3D Neural Nexus nodes.
