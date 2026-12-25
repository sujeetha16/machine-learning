import React, { useEffect, useState } from "react";
import { cpatvApi } from "../services/api";
import type { CounterfactualResponseDTO, StateSnapshot } from "../types/cpatv";

interface CounterfactualWorkbenchProps {
  snapshot: StateSnapshot;
  selectedId: string | null;
  onSelectEntity: (id: string) => void;
}

export const CounterfactualWorkbench: React.FC<CounterfactualWorkbenchProps> = ({
  snapshot,
  selectedId,
  onSelectEntity,
}) => {
  const defaultClaim =
    (selectedId && snapshot.claims.find((c) => c.claim_id === selectedId)?.claim_id) ||
    snapshot.claims[0]?.claim_id ||
    "";
  const [claimId, setClaimId] = useState(defaultClaim);
  const [data, setData] = useState<CounterfactualResponseDTO | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (selectedId && snapshot.claims.some((c) => c.claim_id === selectedId)) {
      setClaimId(selectedId);
    }
  }, [selectedId, snapshot.claims]);

  useEffect(() => {
    if (!claimId) {
      setData(null);
      return;
    }
    setErr(null);
    void cpatvApi
      .getClaimCounterfactuals(claimId)
      .then(setData)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [claimId, snapshot]);

  if (snapshot.claims.length === 0) {
    return <div className="nexus-card">No claims available for counterfactual comparison.</div>;
  }

  return (
    <div className="nexus-card">
      <div className="nexus-section-title">Counterfactual Intervention Workbench (What-If Comparison)</div>
      <div style={{ fontSize: "0.75rem", color: "#94a3b8", marginBottom: 10 }}>
        Separates actual observed results, model-derived allocator outputs, and hypothetical scenarios. Unimplemented outcome probabilities are never invented.
      </div>
      <div style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 12, flexWrap: "wrap" }}>
        <select
          className="nexus-select"
          style={{ maxWidth: 300 }}
          value={claimId}
          onChange={(e) => {
            setClaimId(e.target.value);
            onSelectEntity(e.target.value);
          }}
        >
          {snapshot.claims.map((c) => (
            <option key={c.claim_id} value={c.claim_id}>{c.claim_id}</option>
          ))}
        </select>
        {data && (
          <span className="nexus-badge accent">
            Observed Decision: {data.observed_decision} | Budget: {data.remaining_budget.toFixed(2)}
          </span>
        )}
      </div>

      {err && <div style={{ color: "#fca5a5", fontSize: "0.8rem" }}>{err}</div>}

      {data && (
        <table className="nexus-table">
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Basis</th>
              <th>Verifiers</th>
              <th>Cost</th>
              <th>Rem. Budget</th>
              <th>Action</th>
              <th>Expected Outcome / Note</th>
            </tr>
          </thead>
          <tbody>
            {data.strategies.map((s) => (
              <tr key={s.strategy_id}>
                <td><strong>{s.label}</strong></td>
                <td><span className="nexus-badge">{s.basis}</span></td>
                <td>{s.selected_verifiers.join(", ") || "-"}</td>
                <td>{s.verification_cost.toFixed(2)}</td>
                <td>{s.projected_remaining_budget.toFixed(2)}</td>
                <td>{s.controller_action}</td>
                <td style={{ fontSize: "0.74rem", color: "#cbd5e1" }}>
                  <div>{s.expected_outcome}</div>
                  <div style={{ color: "#94a3b8" }}>{s.unresolved_uncertainty}</div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};
