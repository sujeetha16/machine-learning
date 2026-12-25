import React, { useState } from "react";
import type { StateSnapshot, WorkspaceId } from "../types/cpatv";

interface WorkspacesProps {
  workspace: WorkspaceId;
  snapshot: StateSnapshot;
  onSelectEntity: (id: string) => void;
  onRegisterAgent: (p: {
    agent_id: string;
    provider: string;
    capabilities: string[];
    shared_secret: string;
  }) => Promise<void>;
  onRegisterEvidence: (p: {
    evidence_id: string;
    origin_id: string;
    content_summary: string;
    reliability_prior: number;
    is_independent_source: boolean;
    source_description: string;
  }) => Promise<void>;
  onAddDependency: (p: {
    source_evidence_id: string;
    target_evidence_id: string;
    relation_type: string;
    provenance_record: string;
  }) => Promise<void>;
  onSubmitClaim: (p: {
    claim_id: string;
    author_agent_id: string;
    statement: string;
    prior_belief: number;
    downstream_impact: number;
    evidence_ids: string[];
  }) => Promise<void>;
  onAnalyzeClaim: (claimId: string) => Promise<void>;
  onAllocateClaim: (claimId: string) => Promise<void>;
  onManualIntervention: (claimId: string, action: string) => Promise<void>;
  force2D: boolean;
  setForce2D: (v: boolean) => void;
  reducedMotion: boolean;
  setReducedMotion: (v: boolean) => void;
}

export const Workspaces: React.FC<WorkspacesProps> = ({
  workspace,
  snapshot,
  onSelectEntity,
  onRegisterAgent,
  onRegisterEvidence,
  onAddDependency,
  onSubmitClaim,
  onAnalyzeClaim,
  onAllocateClaim,
  onManualIntervention,
  force2D,
  setForce2D,
  reducedMotion,
  setReducedMotion,
}) => {
  const [agentId, setAgentId] = useState("");
  const [secret, setSecret] = useState("local-secret");

  const [evId, setEvId] = useState("");
  const [evOrigin, setEvOrigin] = useState("");
  const [evSummary, setEvSummary] = useState("");
  const [evPrior, setEvPrior] = useState(0.8);

  const [depSrc, setDepSrc] = useState("");
  const [depDst, setDepDst] = useState("");
  const [depRel, setDepRel] = useState("DIRECTLY_DERIVED_FROM");
  const [depRec, setDepRec] = useState("");

  const [claimId, setClaimId] = useState("");
  const [claimAgent, setClaimAgent] = useState("");
  const [claimStmt, setClaimStmt] = useState("");
  const [claimPrior, setClaimPrior] = useState(0.5);
  const [claimImpact, setClaimImpact] = useState(1.5);
  const [claimEv, setClaimEv] = useState<string[]>([]);

  const [selectedClaim, setSelectedClaim] = useState<string>("");
  const [manualAction, setManualAction] = useState<string>("ALLOW");
  const [auditFilter, setAuditFilter] = useState<string>("ALL");

  const activeClaimId = selectedClaim || snapshot.claims[0]?.claim_id || "";

  if (workspace === "COMMAND") {
    const m = snapshot.metrics;
    return (
      <div>
        <div className="nexus-kpi-grid">
          <div className="nexus-card"><div className="nexus-kpi-lbl">Agents</div><div className="nexus-kpi-val">{m.agents_registered}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Claims</div><div className="nexus-kpi-val">{m.claims_processed}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Evidence</div><div className="nexus-kpi-val">{m.evidence_records}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Dependencies</div><div className="nexus-kpi-val">{m.dependency_edges}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Warnings</div><div className="nexus-kpi-val">{m.provenance_warnings}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Verif. Plans</div><div className="nexus-kpi-val">{m.verification_plans}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Budget Left</div><div className="nexus-kpi-val">{m.remaining_budget.toFixed(2)}</div></div>
          <div className="nexus-card"><div className="nexus-kpi-lbl">Audit Events</div><div className="nexus-kpi-val">{m.audit_events}</div></div>
        </div>

        <div className="nexus-card">
          <div className="nexus-section-title">Controller Decisions (Live Backend State)</div>
          {snapshot.claims.length === 0 ? (
            <div style={{ color: "#94a3b8", fontSize: "0.8rem" }}>No claims processed yet.</div>
          ) : (
            <table className="nexus-table">
              <thead>
                <tr>
                  <th>Claim</th>
                  <th>Author</th>
                  <th>Correlation</th>
                  <th>Decision</th>
                  <th>Verifiers</th>
                </tr>
              </thead>
              <tbody>
                {snapshot.claims.map((c) => {
                  const dec = snapshot.decisions[c.claim_id];
                  const rep = snapshot.correlation_reports[c.claim_id];
                  return (
                    <tr key={c.claim_id} style={{ cursor: "pointer" }} onClick={() => onSelectEntity(c.claim_id)}>
                      <td>{c.claim_id}</td>
                      <td>{c.author_agent_id}</td>
                      <td>{rep?.classification ?? "-"}</td>
                      <td>{dec?.action === "VERIFY" ? "VERIFICATION PLANNED" : dec?.action ?? "-"}</td>
                      <td>{dec?.selected_verifier_ids.join(", ") || "-"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </div>
    );
  }

  if (workspace === "AGENTS") {
    return (
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1.5fr", gap: 12 }}>
        <div className="nexus-card">
          <div className="nexus-section-title">Register Mock Agent</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <input className="nexus-input" placeholder="Unique Agent ID" value={agentId} onChange={(e) => setAgentId(e.target.value)} />
            <input className="nexus-input" type="password" placeholder="HMAC Secret" value={secret} onChange={(e) => setSecret(e.target.value)} />
            <button
              className="nexus-btn"
              onClick={async () => {
                await onRegisterAgent({
                  agent_id: agentId,
                  provider: "mock_local",
                  capabilities: ["SUBMIT_CLAIM", "ATTACH_EVIDENCE"],
                  shared_secret: secret,
                });
                setAgentId("");
              }}
            >
              Register Agent
            </button>
          </div>
        </div>
        <div className="nexus-card">
          <div className="nexus-section-title">Registered Agents (Auth != Reasoning Correctness)</div>
          <table className="nexus-table">
            <thead>
              <tr><th>Agent</th><th>Provider</th><th>Auth</th><th>Capabilities</th><th>Claims</th></tr>
            </thead>
            <tbody>
              {snapshot.agents.map((a) => (
                <tr key={a.agent_id} style={{ cursor: "pointer" }} onClick={() => onSelectEntity(a.agent_id)}>
                  <td>{a.agent_id}</td>
                  <td>{a.provider}</td>
                  <td>{a.auth_mode}</td>
                  <td>{a.capabilities.join(", ")}</td>
                  <td>{a.submitted_claims.length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  if (workspace === "CLAIMS") {
    return (
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1.4fr", gap: 12 }}>
        <div className="nexus-card">
          <div className="nexus-section-title">Submit Claim &amp; Register Evidence</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <input className="nexus-input" placeholder="Claim ID" value={claimId} onChange={(e) => setClaimId(e.target.value)} />
            <select className="nexus-select" value={claimAgent || snapshot.agents[0]?.agent_id || ""} onChange={(e) => setClaimAgent(e.target.value)}>
              {snapshot.agents.map((a) => (
                <option key={a.agent_id} value={a.agent_id}>{a.agent_id}</option>
              ))}
            </select>
            <textarea className="nexus-textarea" rows={2} placeholder="Atomic claim statement" value={claimStmt} onChange={(e) => setClaimStmt(e.target.value)} />
            <div style={{ display: "flex", gap: 8 }}>
              <input className="nexus-input" type="number" step="0.05" min="0" max="1" value={claimPrior} onChange={(e) => setClaimPrior(Number(e.target.value))} />
              <input className="nexus-input" type="number" step="0.1" min="0" value={claimImpact} onChange={(e) => setClaimImpact(Number(e.target.value))} />
            </div>
            <select
              multiple
              className="nexus-select"
              value={claimEv}
              onChange={(e) => setClaimEv(Array.from(e.target.selectedOptions, (o) => o.value))}
            >
              {snapshot.evidence.map((ev) => (
                <option key={ev.evidence_id} value={ev.evidence_id}>{ev.evidence_id} ({ev.origin_id})</option>
              ))}
            </select>
            <button
              className="nexus-btn"
              onClick={async () => {
                await onSubmitClaim({
                  claim_id: claimId,
                  author_agent_id: claimAgent || snapshot.agents[0]?.agent_id || "",
                  statement: claimStmt,
                  prior_belief: claimPrior,
                  downstream_impact: claimImpact,
                  evidence_ids: claimEv,
                });
                setClaimId("");
                setClaimStmt("");
              }}
            >
              Submit Claim to Controller
            </button>
          </div>

          <hr style={{ borderColor: "rgba(148,163,184,0.15)", margin: "14px 0" }} />
          <div className="nexus-section-title">Register Evidence &amp; Dependency</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <input className="nexus-input" placeholder="Evidence ID" value={evId} onChange={(e) => setEvId(e.target.value)} />
            <input className="nexus-input" placeholder="Origin ID (or 'unknown')" value={evOrigin} onChange={(e) => setEvOrigin(e.target.value)} />
            <input className="nexus-input" placeholder="Content Summary" value={evSummary} onChange={(e) => setEvSummary(e.target.value)} />
            <button
              className="nexus-btn secondary"
              onClick={async () => {
                await onRegisterEvidence({
                  evidence_id: evId,
                  origin_id: evOrigin,
                  content_summary: evSummary,
                  reliability_prior: evPrior,
                  is_independent_source: evOrigin.trim().toLowerCase() !== "unknown",
                  source_description: "",
                });
                setEvId("");
                setEvOrigin("");
                setEvSummary("");
              }}
            >
              Register Evidence
            </button>
            {snapshot.evidence.length >= 2 && (
              <>
                <div style={{ display: "flex", gap: 6, marginTop: 6 }}>
                  <select className="nexus-select" value={depSrc || snapshot.evidence[0]?.evidence_id} onChange={(e) => setDepSrc(e.target.value)}>
                    {snapshot.evidence.map((ev) => <option key={ev.evidence_id} value={ev.evidence_id}>{ev.evidence_id}</option>)}
                  </select>
                  <select className="nexus-select" value={depDst || snapshot.evidence[1]?.evidence_id} onChange={(e) => setDepDst(e.target.value)}>
                    {snapshot.evidence.map((ev) => <option key={ev.evidence_id} value={ev.evidence_id}>{ev.evidence_id}</option>)}
                  </select>
                </div>
                <select className="nexus-select" value={depRel} onChange={(e) => setDepRel(e.target.value)}>
                  {["DIRECTLY_DERIVED_FROM", "REPRODUCED_FROM", "SUMMARIZED_FROM", "INHERITED_FROM", "INDEPENDENTLY_OBTAINED_FROM", "UNKNOWN_DEPENDENCY"].map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
                <input className="nexus-input" placeholder="Provenance Record" value={depRec} onChange={(e) => setDepRec(e.target.value)} />
                <button
                  className="nexus-btn secondary"
                  onClick={() =>
                    onAddDependency({
                      source_evidence_id: depSrc || snapshot.evidence[0]?.evidence_id,
                      target_evidence_id: depDst || snapshot.evidence[1]?.evidence_id,
                      relation_type: depRel,
                      provenance_record: depRec,
                    })
                  }
                >
                  Add Dependency Edge
                </button>
              </>
            )}
          </div>
        </div>

        <div className="nexus-card">
          <div className="nexus-section-title">Claim Investigation Table</div>
          <table className="nexus-table">
            <thead><tr><th>Claim</th><th>Agent</th><th>Prior</th><th>Evidence</th><th>Action</th></tr></thead>
            <tbody>
              {snapshot.claims.map((c) => (
                <tr key={c.claim_id} style={{ cursor: "pointer" }} onClick={() => onSelectEntity(c.claim_id)}>
                  <td>{c.claim_id}</td>
                  <td>{c.author_agent_id}</td>
                  <td>{c.prior_belief.toFixed(2)}</td>
                  <td>{c.evidence_ids.join(", ") || "NONE"}</td>
                  <td>{snapshot.decisions[c.claim_id]?.action ?? "UNDER_ANALYSIS"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  if (workspace === "CORRELATION") {
    const rep = snapshot.correlation_reports[activeClaimId];
    return (
      <div className="nexus-card">
        <div className="nexus-section-title">Correlated Evidence Laboratory</div>
        <div style={{ fontSize: "0.75rem", color: "#94a3b8", marginBottom: 10 }}>
          NO_SHARED_ORIGIN_OBSERVED does NOT prove statistical independence. Shared evidence does NOT prove a claim is false.
        </div>
        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
          <select className="nexus-select" style={{ maxWidth: 280 }} value={activeClaimId} onChange={(e) => setSelectedClaim(e.target.value)}>
            {snapshot.claims.map((c) => <option key={c.claim_id} value={c.claim_id}>{c.claim_id}</option>)}
          </select>
          {activeClaimId && (
            <button className="nexus-btn" onClick={() => onAnalyzeClaim(activeClaimId)}>Re-Run Analysis</button>
          )}
        </div>
        {rep ? (
          <div style={{ fontSize: "0.8rem", lineHeight: 1.6 }}>
            <div className="nexus-badge warn">{rep.classification}</div>
            <div style={{ marginTop: 8 }}><strong>Evidence:</strong> {rep.direct_evidence_ids.join(", ") || "None"}</div>
            <div><strong>Origin Families:</strong> {rep.origin_families.join(", ") || "None"}</div>
            <div><strong>All Ancestors:</strong> {rep.all_ancestor_evidence_ids.join(", ") || "None"}</div>
            <div><strong>Reasons:</strong> {rep.reasons.join(", ")}</div>
            {rep.warnings.map((w, i) => (
              <div key={i} style={{ color: "#fbbf24", marginTop: 6 }}>[{w.severity}] {w.warning_code}: {w.message}</div>
            ))}
          </div>
        ) : (
          <div style={{ color: "#94a3b8" }}>No claim selected.</div>
        )}
      </div>
    );
  }

  if (workspace === "VERIFICATION") {
    const plan = snapshot.verification_plans[activeClaimId];
    return (
      <div className="nexus-card">
        <div className="nexus-section-title">Verification Control Center</div>
        <div style={{ fontSize: "0.75rem", color: "#94a3b8", marginBottom: 10 }}>
          VERIFY means VERIFICATION PLANNED / PENDING (external execution not wired in v0.6).
        </div>
        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
          <select className="nexus-select" style={{ maxWidth: 280 }} value={activeClaimId} onChange={(e) => setSelectedClaim(e.target.value)}>
            {snapshot.claims.map((c) => <option key={c.claim_id} value={c.claim_id}>{c.claim_id}</option>)}
          </select>
          {activeClaimId && (
            <button className="nexus-btn" onClick={() => onAllocateClaim(activeClaimId)}>Allocate Verification</button>
          )}
        </div>
        {plan ? (
          <>
            <div style={{ fontSize: "0.8rem", marginBottom: 10 }}>
              <strong>Status:</strong> {plan.lifecycle_status} ({plan.reason}) | <strong>Cost:</strong> {plan.total_cost.toFixed(2)} | <strong>Insufficient Independence:</strong> {String(plan.insufficient_independence)}
            </div>
            <table className="nexus-table">
              <thead><tr><th>Verifier</th><th>Origin Family</th><th>Provenance</th><th>Selected</th><th>Reason</th></tr></thead>
              <tbody>
                {plan.evaluations.map((ev) => (
                  <tr key={ev.verifier_id} style={{ cursor: "pointer" }} onClick={() => onSelectEntity(ev.verifier_id)}>
                    <td>{ev.verifier_id}</td>
                    <td>{ev.origin_family}</td>
                    <td>{ev.status}</td>
                    <td>{ev.selected ? "YES" : "NO"}</td>
                    <td>{ev.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          <div style={{ color: "#94a3b8" }}>No plan available.</div>
        )}
      </div>
    );
  }

  if (workspace === "INTERVENTIONS") {
    const dec = snapshot.decisions[activeClaimId];
    return (
      <div className="nexus-card">
        <div className="nexus-section-title">Controller &amp; Human-Approved Intervention Center</div>
        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
          <select className="nexus-select" style={{ maxWidth: 260 }} value={activeClaimId} onChange={(e) => setSelectedClaim(e.target.value)}>
            {snapshot.claims.map((c) => <option key={c.claim_id} value={c.claim_id}>{c.claim_id}</option>)}
          </select>
          <select className="nexus-select" style={{ maxWidth: 220 }} value={manualAction} onChange={(e) => setManualAction(e.target.value)}>
            {["ALLOW", "REQUEST_EVIDENCE", "VERIFY", "QUARANTINE", "REROUTE", "RESTRICT", "BLOCK", "ABSTAIN"].map((a) => (
              <option key={a} value={a}>{a}</option>
            ))}
          </select>
          {activeClaimId && (
            <button className="nexus-btn" onClick={() => onManualIntervention(activeClaimId, manualAction)}>
              Confirm &amp; Validate Intervention
            </button>
          )}
        </div>
        {dec && (
          <div style={{ fontSize: "0.8rem", color: "#cbd5e1" }}>
            <strong>Current Controller Decision:</strong> {dec.action} ({dec.reason}) | <strong>Budget Cost:</strong> {dec.allocated_cost.toFixed(2)}
          </div>
        )}
      </div>
    );
  }

  if (workspace === "AUDIT") {
    const types = ["ALL", ...Array.from(new Set(snapshot.audit_events.map((e) => e.event_type))).sort()];
    const filtered = auditFilter === "ALL" ? snapshot.audit_events : snapshot.audit_events.filter((e) => e.event_type === auditFilter);
    return (
      <div className="nexus-card">
        <div className="nexus-section-title">Chronological Audit &amp; Traceability (Session-Only, Non-Persistent)</div>
        <select className="nexus-select" style={{ maxWidth: 260, marginBottom: 10 }} value={auditFilter} onChange={(e) => setAuditFilter(e.target.value)}>
          {types.map((t) => <option key={t} value={t}>{t}</option>)}
        </select>
        <table className="nexus-table">
          <thead><tr><th>ID</th><th>Type</th><th>Actor</th><th>Subject</th><th>Source</th></tr></thead>
          <tbody>
            {filtered.slice().reverse().map((ev) => (
              <tr key={ev.event_id}>
                <td>{ev.event_id}</td>
                <td>{ev.event_type}</td>
                <td>{ev.actor_id}</td>
                <td>{ev.subject_id}</td>
                <td>{ev.source}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return (
    <div className="nexus-card">
      <div className="nexus-section-title">System Settings &amp; Runtime Status</div>
      <div style={{ fontSize: "0.8rem", lineHeight: 1.7, color: "#cbd5e1" }}>
        <div><strong>Backend Health:</strong> {snapshot.health} ({snapshot.execution_mode})</div>
        <div><strong>Data Origin:</strong> {snapshot.data_origin}</div>
        <div><strong>External LLM Providers:</strong> Disabled (MockAgentAdapter only)</div>
      </div>
      <div style={{ display: "flex", gap: 16, marginTop: 12, fontSize: "0.8rem" }}>
        <label><input type="checkbox" checked={force2D} onChange={(e) => setForce2D(e.target.checked)} /> Force 2D Fallback Canvas</label>
        <label><input type="checkbox" checked={reducedMotion} onChange={(e) => setReducedMotion(e.target.checked)} /> Reduced Motion</label>
      </div>
    </div>
  );
};
