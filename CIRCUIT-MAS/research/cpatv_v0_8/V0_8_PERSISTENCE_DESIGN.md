# CIRCUIT-MAS v0.8 — Persistence Design
`SQLiteAuditStore` (`backend/services/audit_store.py`) uses `sqlite3` with `PRAGMA foreign_keys = ON` and transactional `with self._connect()` blocks across `verification_executions`, `verification_findings`, `lifecycle_transitions`, and `audit_events`, isolated by `workspace_id`.
