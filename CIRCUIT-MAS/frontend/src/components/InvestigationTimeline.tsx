import React from "react";
import type { StateSnapshot } from "../types/cpatv";

interface InvestigationTimelineProps {
  snapshot: StateSnapshot;
  onSelectEntity: (id: string) => void;
}

function lifecycleBadge(eventType: string, detail: Record<string, unknown>): { label: string; cls: string } {
  if (eventType === "INTERVENTION_DECIDED") {
    const act = String(detail.action || "");
    if (act === "VERIFY") return { label: "PLANNED", cls: "violet" };
    if (act === "BLOCK" || act === "QUARANTINE") return { label: "REJECTED", cls: "danger" };
    if (act === "ABSTAIN" || act === "REQUEST_EVIDENCE") return { label: "ABSTAINED", cls: "warn" };
    return { label: act || "DECIDED", cls: "teal" };
  }
  if (eventType.includes("REJECTED")) return { label: "REJECTED", cls: "danger" };
  if (eventType === "VERIFICATION_ALLOCATED") return { label: "PLANNED", cls: "violet" };
  return { label: "RECORDED", cls: "teal" };
}

export const InvestigationTimeline: React.FC<InvestigationTimelineProps> = ({
  snapshot,
  onSelectEntity,
}) => {
  return (
    <div className="nexus-card">
      <div className="nexus-section-title">Investigation Timeline (Session-Only Chronological Events)</div>
      <div style={{ fontSize: "0.74rem", color: "#94a3b8", marginBottom: 10 }}>
        Distinguishes PLANNED, EXECUTED, VERIFIED, REJECTED, and ABSTAINED. Planned verification is never labeled VERIFIED.
      </div>
      {snapshot.audit_events.length === 0 ? (
        <div style={{ color: "#94a3b8", fontSize: "0.8rem" }}>No investigation events recorded yet.</div>
      ) : (
        <table className="nexus-table">
          <thead>
            <tr><th>Event ID</th><th>Lifecycle</th><th>Event Type</th><th>Actor</th><th>Subject</th><th>Source</th></tr>
          </thead>
          <tbody>
            {snapshot.audit_events.map((ev) => {
              const badge = lifecycleBadge(ev.event_type, ev.detail);
              return (
                <tr key={ev.event_id} style={{ cursor: "pointer" }} onClick={() => onSelectEntity(ev.subject_id)}>
                  <td>{ev.event_id}</td>
                  <td><span className={`nexus-badge ${badge.cls}`}>{badge.label}</span></td>
                  <td>{ev.event_type}</td>
                  <td>{ev.actor_id}</td>
                  <td>{ev.subject_id}</td>
                  <td>{ev.source}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
};
