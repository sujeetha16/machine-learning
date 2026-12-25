"""Lightweight SQLite audit and verification persistence for CIRCUIT-MAS v0.8.

Note: Local SQLite storage improves durability and queryability across requests;
it is NOT claimed to be tamper-proof or cryptographically immutable.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

from cpatv.verification_engine import VerificationExecutionResult


class SQLiteAuditStore:
    """Transactional SQLite store isolated by workspace_id."""

    def __init__(self, db_path: str | Path = "cpatv_audit.db") -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS verification_executions (
                    verification_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    claim_id TEXT NOT NULL,
                    verifier_id TEXT NOT NULL,
                    adapter_id TEXT NOT NULL,
                    execution_status TEXT NOT NULL,
                    provenance_classification TEXT NOT NULL,
                    execution_timestamp TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, verification_id)
                );

                CREATE TABLE IF NOT EXISTS verification_findings (
                    finding_id TEXT NOT NULL,
                    workspace_id TEXT NOT NULL,
                    verification_id TEXT NOT NULL,
                    evidence_id TEXT,
                    check_name TEXT NOT NULL,
                    classification TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, finding_id),
                    FOREIGN KEY (workspace_id, verification_id)
                        REFERENCES verification_executions(workspace_id, verification_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS lifecycle_transitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    verification_id TEXT NOT NULL,
                    from_status TEXT NOT NULL,
                    to_status TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    detail_json TEXT NOT NULL
                );
                """
            )

    def save_execution(self, workspace_id: str, result: VerificationExecutionResult) -> None:
        payload = {
            "checks_performed": list(result.checks_performed),
            "evidence_examined": list(result.evidence_examined),
            "supporting_observations": list(result.supporting_observations),
            "contradictory_observations": list(result.contradictory_observations),
            "missing_information": list(result.missing_information),
            "limitations": list(result.limitations),
        }
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verification_executions (
                    verification_id, workspace_id, claim_id, verifier_id, adapter_id,
                    execution_status, provenance_classification, execution_timestamp, duration_ms, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.verification_id,
                    workspace_id,
                    result.claim_id,
                    result.verifier_id,
                    result.adapter_id,
                    result.execution_status.value,
                    result.provenance_classification,
                    result.execution_timestamp,
                    result.duration_ms,
                    json.dumps(payload),
                ),
            )
            for f in result.findings:
                conn.execute(
                    """
                    INSERT INTO verification_findings (
                        finding_id, workspace_id, verification_id, evidence_id, check_name, classification, detail
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f.finding_id,
                        workspace_id,
                        result.verification_id,
                        f.evidence_id,
                        f.check_name,
                        f.classification.value,
                        f.detail,
                    ),
                )
            for from_st, to_st in result.lifecycle_transitions:
                conn.execute(
                    """
                    INSERT INTO lifecycle_transitions (
                        workspace_id, verification_id, from_status, to_status, timestamp
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (workspace_id, result.verification_id, from_st, to_st, result.execution_timestamp),
                )

    def append_audit_event(
        self,
        workspace_id: str,
        event_id: str,
        event_type: str,
        actor_id: str,
        subject_id: str,
        timestamp: str,
        detail: Dict[str, Any],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (
                    workspace_id, event_id, event_type, actor_id, subject_id, timestamp, detail_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, event_id, event_type, actor_id, subject_id, timestamp, json.dumps(detail)),
            )

    def list_executions(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM verification_executions WHERE workspace_id = ? ORDER BY rowid ASC",
                (workspace_id,),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                f_rows = conn.execute(
                    "SELECT * FROM verification_findings WHERE workspace_id = ? AND verification_id = ?",
                    (workspace_id, r["verification_id"]),
                ).fetchall()
                t_rows = conn.execute(
                    "SELECT from_status, to_status, timestamp FROM lifecycle_transitions WHERE workspace_id = ? AND verification_id = ?",
                    (workspace_id, r["verification_id"]),
                ).fetchall()
                payload = json.loads(r["payload_json"])
                out.append(
                    {
                        "verification_id": r["verification_id"],
                        "claim_id": r["claim_id"],
                        "verifier_id": r["verifier_id"],
                        "adapter_id": r["adapter_id"],
                        "execution_status": r["execution_status"],
                        "provenance_classification": r["provenance_classification"],
                        "execution_timestamp": r["execution_timestamp"],
                        "duration_ms": r["duration_ms"],
                        **payload,
                        "findings": [dict(fr) for fr in f_rows],
                        "lifecycle_transitions": [dict(tr) for tr in t_rows],
                    }
                )
            return out

    def list_audit_events(self, workspace_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events WHERE workspace_id = ? ORDER BY id ASC",
                (workspace_id,),
            ).fetchall()
            return [
                {
                    "event_id": r["event_id"],
                    "event_type": r["event_type"],
                    "actor_id": r["actor_id"],
                    "subject_id": r["subject_id"],
                    "timestamp": r["timestamp"],
                    "detail": json.loads(r["detail_json"]),
                }
                for r in rows
            ]
