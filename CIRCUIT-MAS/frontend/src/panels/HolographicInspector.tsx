import React from "react";
import type { StateSnapshot } from "../types/cpatv";

interface HolographicInspectorProps {
  snapshot: StateSnapshot;
  selectedId: string | null;
  onSelectEntity: (id: string) => void;
}

export const HolographicInspector: React.FC<HolographicInspectorProps> = ({
  snapshot,
  selectedId,
  onSelectEntity,
}) => {
  if (!selectedId) {
    return (
      <aside className="nexus-inspector">
        <div className="nexus-section-title">Contextual Holographic Inspector</div>
        <div className="nexus-card" style={{ color: "#94a3b8", fontSize: "0.78rem" }}>
          Select any Agent, Claim, Evidence, or Verifier node in the 3D Neural Nexus or via Search to inspect live backend provenance.
        </div>
      </aside>
    );
  }

  const agent = snapshot.agents.find((a) => a.agent_id === selectedId);
  const claim = snapshot.claims.find((c) => c.claim_id === selectedId);
  const ev = snapshot.evidence.find((e) => e.evidence_id === selectedId);
  const verifier = snapshot.verifiers.find((v) => v.verifier_id === selectedId);

  return (
    <aside className="nexus-inspector">
      <div className="nexus-section-title">Contextual Holographic Inspector</div>

      {agent && (
        <div className="nexus-card">
          <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: 6 }}>{agent.agent_id}</div>
          <div className="nexus-badge teal" style={{ marginBottom: 8 }}>AGENT &middot; {agent.auth_mode}</div>
          <div style={{ fontSize: "0.78rem", lineHeight: 1.55, color: "#cbd5e1" }}>
            <div><strong>Provider:</strong> {agent.provider}</div>
            <div><strong>Registered:</strong> {agent.active ? "Active" : "Disabled"} (seq {agent.last_seq})</div>
            <div><strong>Capabilities:</strong> {agent.capabilities.join(", ") || "None"}</div>
            <div><strong>Submitted Claims:</strong> {agent.submitted_claims.length}</div>
          </div>
          {agent.submitted_claims.length > 0 && (
            <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 6 }}>
              {agent.submitted_claims.map((cid) => (
                <button key={cid} className="nexus-btn secondary" onClick={() => onSelectEntity(cid)}>
                  {cid}
                </button>
              ))}
            </div>
          )}
          <div style={{ fontSize: "0.7rem", color: "#94a3b8", marginTop: 8 }}>
            HMAC authentication proves local message integrity, not reasoning correctness.
          </div>
        </div>
      )}

      {claim && (
        <div className="nexus-card">
          <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: 6 }}>{claim.claim_id}</div>
          <div style={{ fontSize: "0.78rem", color: "#e2e8f0", marginBottom: 8 }}>{claim.statement}</div>
          <div style={{ fontSize: "0.76rem", lineHeight: 1.55, color: "#cbd5e1" }}>
            <div><strong>Submitting Agent:</strong> {claim.author_agent_id}</div>
            <div><strong>Prior / Impact:</strong> {claim.prior_belief.toFixed(2)} / {claim.downstream_impact.toFixed(1)}</div>
            <div><strong>Evidence Refs:</strong> {claim.evidence_ids.join(", ") || "None"}</div>
          </div>
          {snapshot.correlation_reports[claim.claim_id] && (
            <div style={{ marginTop: 8 }}>
              <div className="nexus-badge warn">
                {snapshot.correlation_reports[claim.claim_id].classification}
              </div>
              {snapshot.correlation_reports[claim.claim_id].warnings.map((w, idx) => (
                <div key={idx} style={{ fontSize: "0.73rem", color: "#fbbf24", marginTop: 6 }}>
                  {w.warning_code}: {w.message}
                </div>
              ))}
            </div>
          )}
          {snapshot.verification_plans[claim.claim_id] && (
            <div style={{ fontSize: "0.76rem", marginTop: 8, color: "#c4b5fd" }}>
              <strong>Verification Plan:</strong> {snapshot.verification_plans[claim.claim_id].lifecycle_status} (
              {snapshot.verification_plans[claim.claim_id].selected_verifier_ids.join(", ") || "None"})
            </div>
          )}
          {snapshot.decisions[claim.claim_id] && (
            <div style={{ fontSize: "0.76rem", marginTop: 4, color: "#7dd3fc" }}>
              <strong>Controller Decision:</strong> {snapshot.decisions[claim.claim_id].action} (
              {snapshot.decisions[claim.claim_id].reason})
            </div>
          )}
        </div>
      )}

      {ev && (
        <div className="nexus-card">
          <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: 6 }}>{ev.evidence_id}</div>
          <div className={`nexus-badge ${ev.unknown_provenance ? "danger" : "teal"}`} style={{ marginBottom: 8 }}>
            {ev.unknown_provenance ? "UNKNOWN PROVENANCE" : `ORIGIN: ${ev.origin_id}`}
          </div>
          <div style={{ fontSize: "0.77rem", lineHeight: 1.55, color: "#cbd5e1" }}>
            <div><strong>Summary:</strong> {ev.content_summary}</div>
            <div><strong>Reliability Prior:</strong> {ev.reliability_prior.toFixed(2)}</div>
            <div><strong>Ancestors:</strong> {ev.ancestors.join(", ") || "None"}</div>
            <div><strong>Descendants:</strong> {ev.descendants.join(", ") || "None"}</div>
          </div>
          {ev.paths.length > 0 && (
            <pre
              style={{
                fontSize: "0.7rem",
                background: "#040711",
                padding: 8,
                borderRadius: 4,
                overflowX: "auto",
                marginTop: 8,
              }}
            >
              {ev.paths.map((p) => p.join(" <- ")).join("\n")}
            </pre>
          )}
        </div>
      )}

      {verifier && (
        <div className="nexus-card">
          <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: 6 }}>{verifier.verifier_id}</div>
          <div className={`nexus-badge ${verifier.provenance_known ? "violet" : "danger"}`} style={{ marginBottom: 8 }}>
            {verifier.provenance_known ? `FAMILY: ${verifier.origin_family}` : "PROVENANCE_UNKNOWN"}
          </div>
          <div style={{ fontSize: "0.77rem", lineHeight: 1.55, color: "#cbd5e1" }}>
            <div><strong>Cost:</strong> {verifier.cost.toFixed(2)}</div>
            <div><strong>Sensitivity / FPR:</strong> {verifier.sensitivity.toFixed(2)} / {verifier.fpr.toFixed(2)}</div>
          </div>
          {Object.values(snapshot.verification_plans).map((plan) => {
            const evalRow = plan.evaluations.find((e) => e.verifier_id === verifier.verifier_id);
            if (!evalRow) return null;
            return (
              <div key={plan.claim_id} style={{ fontSize: "0.73rem", marginTop: 6, color: "#cbd5e1" }}>
                <strong>{plan.claim_id}:</strong> {evalRow.status} ({evalRow.selected ? "SELECTED" : "EXCLUDED"} —{" "}
                {evalRow.reason})
              </div>
            );
          })}
        </div>
      )}

      <div className="nexus-card">
        <div className="nexus-section-title">Related Audit Events</div>
        {(() => {
          const rel = snapshot.audit_events.filter(
            (ev) => ev.actor_id === selectedId || ev.subject_id === selectedId
          );
          if (rel.length === 0) {
            return <div style={{ fontSize: "0.73rem", color: "#94a3b8" }}>No related audit events.</div>;
          }
          return rel.slice(-6).reverse().map((ev) => (
            <div key={ev.event_id} style={{ fontSize: "0.72rem", color: "#cbd5e1", marginBottom: 4 }}>
              <code>{ev.event_id}</code> &middot; {ev.event_type} ({ev.actor_id} &rarr; {ev.subject_id})
            </div>
          ));
        })()}
      </div>
    </aside>
  );
};
