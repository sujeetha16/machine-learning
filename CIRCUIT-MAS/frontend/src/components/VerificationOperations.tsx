import React, { useState } from "react";
import type { StateSnapshot } from "../types/cpatv";

interface VerificationOperationsProps {
  snapshot: StateSnapshot;
  selectedId: string | null;
  onSelectEntity: (id: string) => void;
  onExecuteVerification: (payload: {
    claim_id: string;
    verifier_id?: string;
    adapter_id: string;
    authorized: boolean;
  }) => Promise<void>;
}

export const VerificationOperations: React.FC<VerificationOperationsProps> = ({
  snapshot,
  selectedId,
  onSelectEntity,
  onExecuteVerification,
}) => {
  const defaultClaim =
    (selectedId && snapshot.claims.find((c) => c.claim_id === selectedId)?.claim_id) ||
    snapshot.claims[0]?.claim_id ||
    "";
  const [claimId, setClaimId] = useState(defaultClaim);
  const [adapterId, setAdapterId] = useState(
    snapshot.adapters?.[0]?.adapter_id || "evidence_integrity_v1"
  );
  const [authorized, setAuthorized] = useState(false);

  const activeClaimId = claimId || snapshot.claims[0]?.claim_id || "";
  const plan = snapshot.verification_plans[activeClaimId];
  const claim = snapshot.claims.find((c) => c.claim_id === activeClaimId);
  const results = (snapshot.verification_results || []).filter(
    (r) => !activeClaimId || r.claim_id === activeClaimId
  );

  if (snapshot.claims.length === 0) {
    return <div className="nexus-card">No claims or verification plans available. Load Demo Scenario first.</div>;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="nexus-card">
        <div className="nexus-section-title">Verification Operations Console (Authorized Local Execution)</div>
        <div style={{ fontSize: "0.75rem", color: "#94a3b8", marginBottom: 10 }}>
          Completed local checks do NOT establish universal truth or statistical independence.
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 10 }}>
          <select
            className="nexus-select"
            value={activeClaimId}
            onChange={(e) => {
              setClaimId(e.target.value);
              onSelectEntity(e.target.value);
            }}
          >
            {snapshot.claims.map((c) => (
              <option key={c.claim_id} value={c.claim_id}>
                {c.claim_id} ({snapshot.verification_plans[c.claim_id]?.lifecycle_status ?? "UNPLANNED"})
              </option>
            ))}
          </select>
          <select
            className="nexus-select"
            value={adapterId}
            onChange={(e) => setAdapterId(e.target.value)}
          >
            {(snapshot.adapters || []).map((a) => (
              <option key={a.adapter_id} value={a.adapter_id}>
                {a.adapter_id}
              </option>
            ))}
          </select>
        </div>

        {claim && (
          <div style={{ fontSize: "0.78rem", color: "#cbd5e1", marginBottom: 10 }}>
            <strong>Claim:</strong> {claim.statement} | <strong>Evidence:</strong>{" "}
            {claim.evidence_ids.join(", ") || "None"}
          </div>
        )}

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
          <label style={{ fontSize: "0.78rem", color: "#e2e8f0", display: "flex", alignItems: "center", gap: 6 }}>
            <input
              type="checkbox"
              checked={authorized}
              onChange={(e) => setAuthorized(e.target.checked)}
            />
            I explicitly authorize local verification execution for this plan
          </label>
          <button
            className="nexus-btn"
            disabled={!activeClaimId}
            onClick={() =>
              void onExecuteVerification({
                claim_id: activeClaimId,
                verifier_id: plan?.selected_verifier_ids[0],
                adapter_id: adapterId,
                authorized,
              })
            }
          >
            Execute Authorized Verification
          </button>
        </div>
      </div>

      <div className="nexus-card">
        <div className="nexus-section-title">Structured Verification Results &amp; Findings (SQLite Persisted)</div>
        {results.length === 0 ? (
          <div style={{ color: "#94a3b8", fontSize: "0.8rem" }}>
            No verification executions recorded yet for {activeClaimId}.
          </div>
        ) : (
          results.map((res) => (
            <div key={res.verification_id} className="nexus-card" style={{ marginBottom: 8 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong>
                  {res.verification_id} &middot; {res.adapter_id} ({res.verifier_id})
                </strong>
                <span
                  className={`nexus-badge ${
                    res.execution_status === "COMPLETED"
                      ? "teal"
                      : res.execution_status === "FAILED"
                      ? "danger"
                      : "warn"
                  }`}
                >
                  {res.execution_status}
                </span>
              </div>
              <div style={{ fontSize: "0.73rem", color: "#94a3b8", marginTop: 4 }}>
                Checks: {res.checks_performed.join(", ")} | Duration: {res.duration_ms} ms
              </div>
              <table className="nexus-table" style={{ marginTop: 8 }}>
                <thead>
                  <tr><th>Finding</th><th>Evidence</th><th>Check</th><th>Classification</th><th>Detail</th></tr>
                </thead>
                <tbody>
                  {res.findings.map((f) => (
                    <tr key={f.finding_id}>
                      <td>{f.finding_id}</td>
                      <td>{f.evidence_id || "-"}</td>
                      <td>{f.check_name}</td>
                      <td>{f.classification}</td>
                      <td>{f.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))
        )}
      </div>
    </div>
  );
};
