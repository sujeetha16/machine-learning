import type {
  CausalPropagationDTO,
  CommandResponseDTO,
  CounterfactualResponseDTO,
  StateSnapshot,
} from "../types/cpatv";

const API_BASE = "/api";

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const cpatvApi = {
  getState: () => request<StateSnapshot>("/state"),
  loadDemo: () => request<StateSnapshot>("/demo/load", { method: "POST" }),
  resetWorkspace: (total_budget = 1.0, omega_eff = 0.65) =>
    request<StateSnapshot>("/workspace/reset", {
      method: "POST",
      body: JSON.stringify({ total_budget, omega_eff }),
    }),
  registerAgent: (payload: {
    agent_id: string;
    provider: string;
    capabilities: string[];
    shared_secret: string;
  }) => request<StateSnapshot>("/agents", { method: "POST", body: JSON.stringify(payload) }),
  registerEvidence: (payload: {
    evidence_id: string;
    origin_id: string;
    content_summary: string;
    reliability_prior: number;
    is_independent_source: boolean;
    source_description: string;
  }) => request<StateSnapshot>("/evidence", { method: "POST", body: JSON.stringify(payload) }),
  addDependency: (payload: {
    source_evidence_id: string;
    target_evidence_id: string;
    relation_type: string;
    provenance_record: string;
  }) => request<StateSnapshot>("/dependencies", { method: "POST", body: JSON.stringify(payload) }),
  submitClaim: (payload: {
    claim_id: string;
    author_agent_id: string;
    statement: string;
    prior_belief: number;
    downstream_impact: number;
    evidence_ids: string[];
  }) => request<StateSnapshot>("/claims", { method: "POST", body: JSON.stringify(payload) }),
  analyzeClaim: (claimId: string) =>
    request<StateSnapshot>(`/claims/${encodeURIComponent(claimId)}/analyze`, { method: "POST" }),
  allocateClaim: (claimId: string) =>
    request<StateSnapshot>(`/claims/${encodeURIComponent(claimId)}/allocate`, { method: "POST" }),
  manualIntervention: (claim_id: string, action: string) =>
    request<StateSnapshot>("/interventions", {
      method: "POST",
      body: JSON.stringify({ claim_id, action }),
    }),
  getLineage: (entityId: string) =>
    request<{ upstream: string[]; downstream: string[] }>(
      `/entities/${encodeURIComponent(entityId)}/lineage`
    ),
  getClaimPropagation: (claimId: string) =>
    request<CausalPropagationDTO>(`/claims/${encodeURIComponent(claimId)}/propagation`),
  getClaimCounterfactuals: (claimId: string) =>
    request<CounterfactualResponseDTO>(`/claims/${encodeURIComponent(claimId)}/counterfactuals`),
  runCommand: (command: string) =>
    request<CommandResponseDTO>("/command", {
      method: "POST",
      body: JSON.stringify({ command }),
    }),
  executeVerification: (payload: {
    claim_id: string;
    verifier_id?: string;
    adapter_id: string;
    authorized: boolean;
  }) =>
    request<{ execution: Record<string, unknown>; snapshot: StateSnapshot }>("/verifications/execute", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
