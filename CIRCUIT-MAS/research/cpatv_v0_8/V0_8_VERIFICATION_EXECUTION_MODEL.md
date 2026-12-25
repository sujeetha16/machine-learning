# CIRCUIT-MAS v0.8 — Verification Execution Model
- Lifecycle statuses: `NOT_REQUESTED`, `PLANNED`, `QUEUED`, `EXECUTING`, `COMPLETED`, `FAILED`, `INCONCLUSIVE`, `REJECTED`.
- Finding classifications: `CHECK_PASSED`, `CHECK_FAILED`, `CHECK_INCONCLUSIVE`, `CHECK_NOT_APPLICABLE`.
- Explicit authorization (`authorized=True`) and duplicate-execution protection (`(claim_id, verifier_id, adapter_id)`) enforced in Python.
