import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  Clock,
  Cpu,
  Database,
  Eye,
  GitBranch,
  Layers,
  RefreshCw,
  Search,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Sliders,
} from "lucide-react";
import { CausalPropagationLab } from "./components/CausalPropagationLab";
import { CounterfactualWorkbench } from "./components/CounterfactualWorkbench";
import { InvestigationTimeline } from "./components/InvestigationTimeline";
import { VerificationOperations } from "./components/VerificationOperations";
import { Workspaces } from "./components/Workspaces";
import { HolographicInspector } from "./panels/HolographicInspector";
import { NeuralNexusScene } from "./scenes/NeuralNexusScene";
import { cpatvApi } from "./services/api";
import type { StateSnapshot, WorkspaceId } from "./types/cpatv";

const WORKSPACE_NAV: { id: WorkspaceId; label: string; icon: React.ReactNode }[] = [
  { id: "NEXUS", label: "Intelligence Observatory", icon: <Eye size={14} /> },
  { id: "CAUSAL_LAB", label: "Causal Propagation Lab", icon: <GitBranch size={14} /> },
  { id: "COUNTERFACTUALS", label: "Counterfactual Workbench", icon: <Sliders size={14} /> },
  { id: "TIMELINE", label: "Investigation Timeline", icon: <Clock size={14} /> },
  { id: "COMMAND", label: "Command Center", icon: <Cpu size={14} /> },
  { id: "AGENTS", label: "Agent Intelligence", icon: <Layers size={14} /> },
  { id: "CLAIMS", label: "Claim Investigation", icon: <Database size={14} /> },
  { id: "CORRELATION", label: "Correlation Lab", icon: <GitBranch size={14} /> },
  { id: "VERIFICATION", label: "Verification Control", icon: <ShieldCheck size={14} /> },
  { id: "INTERVENTIONS", label: "Intervention Center", icon: <ShieldAlert size={14} /> },
  { id: "AUDIT", label: "Audit & Traceability", icon: <Activity size={14} /> },
  { id: "SETTINGS", label: "System Settings", icon: <Settings size={14} /> },
];

export function App() {
  const [snapshot, setSnapshot] = useState<StateSnapshot | null>(null);
  const [workspace, setWorkspace] = useState<WorkspaceId>("NEXUS");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [includeTypes, setIncludeTypes] = useState<string[]>(["Agent", "Claim", "Evidence", "Verifier"]);
  const [highlightMode, setHighlightMode] = useState<string>("None");
  const [lineage, setLineage] = useState<{ upstream: string[]; downstream: string[] }>({ upstream: [], downstream: [] });
  const [force2D, setForce2D] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);
  const [commandNote, setCommandNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const handleRunCommand = useCallback(async () => {
    const q = searchQuery.trim();
    if (!q) return;
    setError(null);
    setCommandNote(null);
    try {
      const res = await cpatvApi.runCommand(q);
      if (res.target_id) setSelectedId(res.target_id);
      if (res.highlight_mode) setHighlightMode(res.highlight_mode);
      if (res.target_workspace === "CAUSAL_LAB") setWorkspace("CAUSAL_LAB");
      else if (res.target_workspace === "OBSERVATORY") setWorkspace("NEXUS");
      setCommandNote(res.message);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [searchQuery]);

  const runOp = useCallback(async (fn: () => Promise<StateSnapshot>, autoSelect?: string) => {
    setBusy(true);
    setError(null);
    try {
      const next = await fn();
      setSnapshot(next);
      if (autoSelect) setSelectedId(autoSelect);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void runOp(() => cpatvApi.getState());
  }, [runOp]);

  useEffect(() => {
    if (!selectedId) {
      setLineage({ upstream: [], downstream: [] });
      return;
    }
    void cpatvApi.getLineage(selectedId).then(setLineage).catch(() => setLineage({ upstream: [], downstream: [] }));
  }, [selectedId, snapshot]);

  const searchResults = useMemo(() => {
    if (!snapshot) return [];
    const q = searchQuery.trim().toLowerCase();
    const items: { id: string; kind: string }[] = [];
    snapshot.agents.forEach((a) => {
      if (!q || a.agent_id.toLowerCase().includes(q)) items.push({ id: a.agent_id, kind: "Agent" });
    });
    snapshot.claims.forEach((c) => {
      if (!q || c.claim_id.toLowerCase().includes(q) || c.statement.toLowerCase().includes(q)) {
        items.push({ id: c.claim_id, kind: "Claim" });
      }
    });
    snapshot.evidence.forEach((e) => {
      if (!q || e.evidence_id.toLowerCase().includes(q) || e.origin_id.toLowerCase().includes(q)) {
        items.push({ id: e.evidence_id, kind: "Evidence" });
      }
    });
    snapshot.verifiers.forEach((v) => {
      if (!q || v.verifier_id.toLowerCase().includes(q)) items.push({ id: v.verifier_id, kind: "Verifier" });
    });
    return items;
  }, [snapshot, searchQuery]);

  const highlightedIds = useMemo(() => {
    const ids = new Set<string>();
    if (!snapshot) return ids;
    if (selectedId) ids.add(selectedId);
    if (highlightMode === "Upstream Trace") lineage.upstream.forEach((id) => ids.add(id));
    if (highlightMode === "Downstream Trace") lineage.downstream.forEach((id) => ids.add(id));
    if (highlightMode === "Shared-Origin Highlight") {
      Object.values(snapshot.correlation_reports).forEach((rep) => {
        if (rep.classification === "CONFIRMED_SHARED_ORIGIN") {
          ids.add(rep.claim_id);
          rep.all_ancestor_evidence_ids.forEach((a) => ids.add(a));
        }
      });
    }
    if (highlightMode === "Unknown-Provenance Highlight") {
      snapshot.evidence.forEach((e) => {
        if (e.unknown_provenance) ids.add(e.evidence_id);
      });
    }
    return ids;
  }, [snapshot, selectedId, highlightMode, lineage]);

  const toggleType = (t: string) => {
    setIncludeTypes((prev) => (prev.includes(t) ? prev.filter((x) => x !== t) : [...prev, t]));
  };

  return (
    <div className="nexus-shell">
      <header className="nexus-topbar">
        <div className="nexus-brand">
          <div>
            <div className="nexus-brand-title">CIRCUIT-MAS</div>
            <div className="nexus-brand-sub">Observatory v0.7</div>
          </div>
        </div>

        <div className="nexus-search-wrap">
          <Search size={14} color="#22d3ee" />
          <input
            className="nexus-input"
            placeholder="Command or search (e.g., Investigate claim_alpha, Show unknown provenance)..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void handleRunCommand();
            }}
          />
          <button className="nexus-btn secondary" onClick={() => void handleRunCommand()}>
            Run
          </button>
          {searchResults.length > 0 && (
            <select
              className="nexus-select"
              style={{ maxWidth: 165 }}
              value={selectedId ?? ""}
              onChange={(e) => setSelectedId(e.target.value || null)}
            >
              <option value="">Jump to entity...</option>
              {searchResults.map((r) => (
                <option key={r.id} value={r.id}>{r.kind}: {r.id}</option>
              ))}
            </select>
          )}
        </div>

        <div className="nexus-pills">
          <span className={`nexus-pill ${snapshot ? "ok" : ""}`}>
            {snapshot ? `HEALTH: ${snapshot.health}` : "BACKEND DISCONNECTED"}
          </span>
          <span className="nexus-pill accent">
            {snapshot ? `BUDGET: ${snapshot.metrics.remaining_budget.toFixed(2)}/${snapshot.metrics.total_budget.toFixed(2)}` : "OFFLINE"}
          </span>
        </div>
      </header>

      <div className="nexus-body">
        <aside className="nexus-sidebar">
          <div>
            <div className="nexus-section-title">Workspaces</div>
            {WORKSPACE_NAV.map((item) => (
              <button
                key={item.id}
                className={`nexus-nav-btn ${workspace === item.id ? "active" : ""}`}
                onClick={() => setWorkspace(item.id)}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <button className="nexus-btn" disabled={busy} onClick={() => void runOp(() => cpatvApi.loadDemo(), "claim_alpha")}>
              Load Demo Scenario
            </button>
            <button
              className="nexus-btn secondary"
              disabled={busy}
              onClick={() => void runOp(() => cpatvApi.resetWorkspace(1.0, 0.65)).then(() => setSelectedId(null))}
            >
              <RefreshCw size={12} /> Reset Workspace
            </button>
            <div style={{ fontSize: "0.68rem", color: "#64748b", marginTop: 4 }}>
              Python CPATV engine authoritative. External LLM APIs disabled.
            </div>
          </div>
        </aside>

        <main className="nexus-main">
          {error && (
            <div className="nexus-card" style={{ borderColor: "#ef4444", color: "#fca5a5", fontSize: "0.8rem" }}>
              Backend Error: {error}
            </div>
          )}
          {commandNote && (
            <div className="nexus-card" style={{ borderColor: "#22d3ee", color: "#a5f3fc", fontSize: "0.78rem" }}>
              {commandNote}
            </div>
          )}

          {!snapshot ? (
            <div className="nexus-card">Connecting to Python CPATV backend...</div>
          ) : workspace === "NEXUS" ? (
            <div style={{ display: "flex", flexDirection: "column", height: "100%", gap: 10 }}>
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {["Agent", "Claim", "Evidence", "Verifier"].map((t) => (
                    <button
                      key={t}
                      className={`nexus-btn ${includeTypes.includes(t) ? "" : "secondary"}`}
                      onClick={() => toggleType(t)}
                    >
                      {t}
                    </button>
                  ))}
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                  <select className="nexus-select" style={{ width: 210 }} value={highlightMode} onChange={(e) => setHighlightMode(e.target.value)}>
                    <option value="None">Highlight: None</option>
                    <option value="Upstream Trace">Upstream Trace</option>
                    <option value="Downstream Trace">Downstream Trace</option>
                    <option value="Shared-Origin Highlight">Shared-Origin Highlight</option>
                    <option value="Unknown-Provenance Highlight">Unknown-Provenance Highlight</option>
                  </select>
                  <button className="nexus-btn secondary" onClick={() => setForce2D((v) => !v)}>
                    {force2D ? "3D Spatial View" : "2D Structured View"}
                  </button>
                  <button className="nexus-btn secondary" onClick={() => setResetSignal((n) => n + 1)}>
                    Fit / Reset Camera
                  </button>
                </div>
              </div>

              <div style={{ flex: 1, minHeight: 460 }}>
                <NeuralNexusScene
                  nodes={snapshot.graph_nodes}
                  edges={snapshot.graph_edges}
                  selectedId={selectedId}
                  onSelect={(id) => setSelectedId(id)}
                  includeTypes={includeTypes}
                  highlightMode={highlightMode}
                  highlightedIds={highlightedIds}
                  reducedMotion={reducedMotion}
                  force2D={force2D}
                  resetSignal={resetSignal}
                />
              </div>
            </div>
          ) : workspace === "CAUSAL_LAB" ? (
            <CausalPropagationLab
              snapshot={snapshot}
              selectedId={selectedId}
              onSelectEntity={(id) => setSelectedId(id)}
            />
          ) : workspace === "COUNTERFACTUALS" ? (
            <CounterfactualWorkbench
              snapshot={snapshot}
              selectedId={selectedId}
              onSelectEntity={(id) => setSelectedId(id)}
            />
          ) : workspace === "TIMELINE" ? (
            <InvestigationTimeline
              snapshot={snapshot}
              onSelectEntity={(id) => setSelectedId(id)}
            />
          ) : workspace === "VERIFICATION" ? (
            <VerificationOperations
              snapshot={snapshot}
              selectedId={selectedId}
              onSelectEntity={(id) => setSelectedId(id)}
              onExecuteVerification={async (payload) => {
                setBusy(true);
                setError(null);
                try {
                  const res = await cpatvApi.executeVerification(payload);
                  setSnapshot(res.snapshot);
                  setSelectedId(payload.claim_id);
                } catch (err) {
                  setError(err instanceof Error ? err.message : String(err));
                } finally {
                  setBusy(false);
                }
              }}
            />
          ) : (
            <Workspaces
              workspace={workspace}
              snapshot={snapshot}
              onSelectEntity={(id) => setSelectedId(id)}
              onRegisterAgent={(p) => runOp(() => cpatvApi.registerAgent(p), p.agent_id)}
              onRegisterEvidence={(p) => runOp(() => cpatvApi.registerEvidence(p), p.evidence_id)}
              onAddDependency={(p) => runOp(() => cpatvApi.addDependency(p), p.target_evidence_id)}
              onSubmitClaim={(p) => runOp(() => cpatvApi.submitClaim(p), p.claim_id)}
              onAnalyzeClaim={(cid) => runOp(() => cpatvApi.analyzeClaim(cid), cid)}
              onAllocateClaim={(cid) => runOp(() => cpatvApi.allocateClaim(cid), cid)}
              onManualIntervention={(cid, act) => runOp(() => cpatvApi.manualIntervention(cid, act), cid)}
              force2D={force2D}
              setForce2D={setForce2D}
              reducedMotion={reducedMotion}
              setReducedMotion={setReducedMotion}
            />
          )}
        </main>

        {snapshot ? (
          <HolographicInspector snapshot={snapshot} selectedId={selectedId} onSelectEntity={(id) => setSelectedId(id)} />
        ) : (
          <aside className="nexus-inspector" />
        )}
      </div>
    </div>
  );
}

export default App;
