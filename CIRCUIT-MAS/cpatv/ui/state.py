"""Session and workspace state management for CPATV v0.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from cpatv import (
    AgentRegistry,
    CPATVController,
    CorrelatedEvidenceAnalyzer,
    CorrelatedEvidenceReport,
    EvidenceDependencyGraph,
    PropagationAwareVerificationAllocator,
    ProvenanceGraph,
    VerificationPlan,
    VerifierProfile,
)


@dataclass
class CPATVWorkspaceState:
    """Isolated in-memory workspace state backed by real CPATV v0.1 + v0.2 objects."""

    registry: AgentRegistry
    provenance_graph: ProvenanceGraph
    dependency_graph: EvidenceDependencyGraph
    verifiers: List[VerifierProfile]
    allocator: PropagationAwareVerificationAllocator
    controller: CPATVController
    analyzer: CorrelatedEvidenceAnalyzer
    total_budget: float = 1.0
    omega_eff: float = 0.65
    seq_counters: Dict[str, int] = field(default_factory=dict)
    nonce_counter: int = 0
    demo_loaded: bool = False
    data_origin: str = "Live Local Session"
    last_reports: Dict[str, CorrelatedEvidenceReport] = field(default_factory=dict)
    last_plans: Dict[str, VerificationPlan] = field(default_factory=dict)
    ui_events: List[Dict[str, Any]] = field(default_factory=list)
