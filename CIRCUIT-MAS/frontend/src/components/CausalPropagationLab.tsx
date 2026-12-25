import React, { useEffect, useState } from "react";
import { cpatvApi } from "../services/api";
import type { CausalPropagationDTO, StateSnapshot } from "../types/cpatv";

interface CausalPropagationLabProps {
  snapshot: StateSnapshot;
  selectedId: string | null;
  onSelectEntity: (id: string) => void;
}

export const CausalPropagationLab: React.FC<CausalPropagationLabProps> = ({
  snapshot,
  selectedId,
  onSelectEntity,
}) => {
  const defaultClaim =
    (selectedId && snapshot.claims.find((c) => c.claim_id === selectedId)?.claim_id) ||
    snapshot.claims[0]?.claim_id ||
    "";
  const [claimId, setClaimId] = useState(defaultClaim);
  const [data, setData] = useState<CausalPropagationDTO | null>(null);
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
      .getClaimPropagation(claimId)
      .then(setData)
      .catch((e) => setErr(e instanceof Error ? e.message : String(e)));
  }, [claimId, snapshot]);

  if (snapshot.claims.length === 0) {
    return <div className="nexus-card">No claims available. Load the Demo Scenario or submit a claim first.</div>;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <div className="nexus-card">
        <div className="nexus-section-title">Causal Propagation Lab (Backend Provenance Trace)</div>
        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <select
            className="nexus-select"
            style={{ maxWidth: 320 }}
            value={claimId}
            onChange={(e) => {
              setClaimId(e.target.value);
              onSelectEntity(e.target.value);
            }}
          >
            {snapshot.claims.map((c) => (
              <option key={c.claim_id} value={c.claim_id}>
                {c.claim_id} — {c.author_agent_id}
              </option>
            ))}
          </select>
          <span style={{ fontSize: "0.74rem", color: "#94a3b8" }}>
            Graph connectivity is NOT proof of causal influence or statistical independence.
          </span>
        </div>
      </div>

      {err && <div className="nexus-card" style={{ borderColor: "#ef4444", color: "#fca5a5" }}>{err}</div>}

      {data && (
        <>
          <div className="nexus-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <strong>{data.claim_id}</strong>
              <span className="nexus-badge warn">{data.classification}</span>
            </div>
            <div style={{ fontSize: "0.82rem", color: "#e2e8f0", marginTop: 6 }}>{data.statement}</div>
            <div style={{ fontSize: "0.76rem", color: "#94a3b8", marginTop: 6 }}>
              Submitting Agent: <code>{data.submitting_agent}</code> | Origin Families:{" "}
              <code>{data.origin_families.join(", ") || "None"}</code> | Derived Claims:{" "}
              <code>{data.derived_from_claims.join(", ") || "None"}</code> | Downstream Claims:{" "}
              <code>{data.downstream_claims.join(", ") || "None"}</code>
            </div>
          </div>

          <div className="nexus-card">
            <div className="nexus-section-title">Supporting Evidence &amp; Upstream Ancestors</div>
            {data.supporting_evidence.length === 0 ? (
              <div style={{ color: "#f87171", fontSize: "0.8rem" }}>No supporting evidence attached.</div>
            ) : (
              <table className="nexus-table">
                <thead>
                  <tr><th>Evidence</th><th>Origin</th><th>Prior</th><th>Upstream Ancestors</th><th>Summary</th></tr>
                </thead>
                <tbody>
                  {data.supporting_evidence.map((ev) => (
                    <tr key={ev.evidence_id} style={{ cursor: "pointer" }} onClick={() => onSelectEntity(ev.evidence_id)}>
                      <td>{ev.evidence_id}</td>
                      <td>{ev.origin_id}</td>
                      <td>{ev.reliability_prior.toFixed(2)}</td>
                      <td>{ev.upstream_ancestors.join(", ") || "None"}</td>
                      <td>{ev.content_summary}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="nexus-card">
            <div className="nexus-section-title">Dependency Paths, Warnings &amp; Remaining Uncertainty</div>
            {data.dependency_paths.length > 0 && (
              <pre style={{ fontSize: "0.74rem", background: "#040711", padding: 10, borderRadius: 6, overflowX: "auto" }}>
                {data.dependency_paths.map((p) => p.join(" <- ")).join("\n")}
              </pre>
            )}
            {data.warnings.map((w, i) => (
              <div key={i} style={{ fontSize: "0.77rem", color: "#fbbf24", marginTop: 6 }}>
                [{w.severity}] {w.warning_code}: {w.message}
              </div>
            ))}
            <div style={{ fontSize: "0.74rem", color: "#94a3b8", marginTop: 8 }}>{data.remaining_uncertainty}</div>
          </div>
        </>
      )}
    </div>
  );
};
