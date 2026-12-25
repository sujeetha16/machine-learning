export interface GraphNode {
  id: string;
  raw_id: string;
  kind: "Agent" | "Claim" | "Evidence" | "EvidenceUnknown" | "Verifier";
  label: string;
  x: number;
  y: number;
  z: number;
  status: string;
  meta: Record<string, unknown>;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  relation: string;
  category: string;
}

export interface AgentDTO {
  agent_id: string;
  provider: string;
  active: boolean;
  auth_mode: string;
  last_seq: number;
  capabilities: string[];
  submitted_claims: string[];
}

export interface ClaimDTO {
  claim_id: string;
  author_agent_id: string;
  statement: string;
  prior_belief: number;
  downstream_impact: number;
  evidence_ids: string[];
}

export interface EvidenceDTO {
  evidence_id: string;
  origin_id: string;
  content_summary: string;
  reliability_prior: number;
  is_independent_source: boolean;
  unknown_provenance: boolean;
  metadata: Record<string, unknown>;
  ancestors: string[];
  descendants: string[];
  paths: string[][];
}

export interface DependencyDTO {
  source_evidence_id: string;
  target_evidence_id: string;
  relation_type: string;
  provenance_record: string;
  timestamp_or_event_id?: string | null;
  uncertainty_note?: string | null;
}

export interface VerifierDTO {
  verifier_id: string;
  origin_family: string;
  sensitivity: number;
  fpr: number;
  cost: number;
  provenance_known: boolean;
  evidence_ids: string[];
}

export interface CorrelationReportDTO {
  claim_id: string;
  classification: string;
  direct_evidence_ids: string[];
  direct_origins: string[];
  all_ancestor_evidence_ids: string[];
  origin_families: string[];
  shared_origin_claims: Record<string, string[]>;
  warnings: {
    warning_code: string;
    severity: string;
    involved_evidence_ids: string[];
    shared_ancestors: string[];
    message: string;
  }[];
  dependency_paths: string[][];
  reasons: string[];
}

export interface VerificationPlanDTO {
  claim_id: string;
  selected_verifier_ids: string[];
  total_cost: number;
  effective_independent_origins: number;
  recommended_action: string;
  lifecycle_status: string;
  reason: string;
  insufficient_independence: boolean;
  evaluations: {
    verifier_id: string;
    origin_family: string;
    status: string;
    selected: boolean;
    reason: string;
    overlapping_origins: string[];
    overlapping_ancestors: string[];
  }[];
}

export interface DecisionDTO {
  claim_id: string;
  action: string;
  reason: string;
  selected_verifier_ids: string[];
  allocated_cost: number;
  effective_independent_origins: number;
  shared_origin_claims: string[];
  contradictions_detected: number;
}

export interface AuditEventDTO {
  event_id: string;
  timestamp?: string;
  source: string;
  event_type: string;
  actor_id: string;
  subject_id: string;
  detail: Record<string, unknown>;
}

export interface StateSnapshot {
  health: string;
  execution_mode: string;
  data_origin: string;
  demo_loaded: boolean;
  metrics: {
    agents_registered: number;
    claims_processed: number;
    evidence_records: number;
    dependency_edges: number;
    provenance_warnings: number;
    verification_plans: number;
    controller_decisions: number;
    audit_events: number;
    remaining_budget: number;
    total_budget: number;
    data_origin: string;
  };
  agents: AgentDTO[];
  claims: ClaimDTO[];
  evidence: EvidenceDTO[];
  dependencies: DependencyDTO[];
  verifiers: VerifierDTO[];
  correlation_reports: Record<string, CorrelationReportDTO>;
  verification_plans: Record<string, VerificationPlanDTO>;
  decisions: Record<string, DecisionDTO>;
  graph_nodes: GraphNode[];
  graph_edges: GraphEdge[];
  audit_events: AuditEventDTO[];
  verification_results?: VerificationExecutionResultDTO[];
  adapters?: { adapter_id: string; description: string }[];
  workspace_id?: string;
}

export interface VerificationExecutionResultDTO {
  verification_id: string;
  claim_id: string;
  verifier_id: string;
  adapter_id: string;
  execution_status: string;
  provenance_classification: string;
  execution_timestamp: string;
  duration_ms: number;
  checks_performed: string[];
  evidence_examined: string[];
  supporting_observations: string[];
  contradictory_observations: string[];
  missing_information: string[];
  limitations: string[];
  findings: {
    finding_id: string;
    evidence_id: string | null;
    check_name: string;
    classification: string;
    detail: string;
  }[];
  lifecycle_transitions: { from_status: string; to_status: string; timestamp: string }[];
}

export interface CausalPropagationDTO {
  claim_id: string;
  statement: string;
  submitting_agent: string;
  prior_belief: number;
  downstream_impact: number;
  supporting_evidence: {
    evidence_id: string;
    origin_id: string;
    content_summary: string;
    reliability_prior: number;
    upstream_ancestors: string[];
  }[];
  derived_from_claims: string[];
  downstream_claims: string[];
  origin_families: string[];
  all_ancestor_evidence_ids: string[];
  shared_origin_claims: Record<string, string[]>;
  dependency_paths: string[][];
  classification: string;
  warnings: { warning_code: string; severity: string; message: string }[];
  reasons: string[];
  remaining_uncertainty: string;
}

export interface CounterfactualStrategyDTO {
  strategy_id: string;
  label: string;
  basis: string;
  selected_verifiers: string[];
  verifier_provenance_status: string;
  verification_cost: number;
  projected_remaining_budget: number;
  documented_dependency_overlap: string;
  controller_action: string;
  expected_outcome: string;
  unresolved_uncertainty: string;
}

export interface CounterfactualResponseDTO {
  claim_id: string;
  observed_decision: string;
  remaining_budget: number;
  strategies: CounterfactualStrategyDTO[];
}

export interface CommandResponseDTO {
  ok: boolean;
  command_type: string;
  target_id: string | null;
  target_workspace: string | null;
  highlight_mode: string | null;
  matched_ids: string[];
  message: string;
}

export type WorkspaceId =
  | "NEXUS"
  | "CAUSAL_LAB"
  | "COUNTERFACTUALS"
  | "TIMELINE"
  | "COMMAND"
  | "AGENTS"
  | "CLAIMS"
  | "CORRELATION"
  | "VERIFICATION"
  | "INTERVENTIONS"
  | "AUDIT"
  | "SETTINGS";
