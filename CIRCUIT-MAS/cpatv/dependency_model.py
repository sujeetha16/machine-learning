"""Explicit evidence-source dependency graph G_E = (V_E, E_D) for CPATV v0.2."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from .errors import ProvenanceError, ValidationError
from .models import EvidenceRecord


class DependencyRelationType(str, Enum):
    """Explicit dependency relationships between evidence items."""

    DIRECTLY_DERIVED_FROM = "DIRECTLY_DERIVED_FROM"
    REPRODUCED_FROM = "REPRODUCED_FROM"
    SUMMARIZED_FROM = "SUMMARIZED_FROM"
    INHERITED_FROM = "INHERITED_FROM"
    INDEPENDENTLY_OBTAINED_FROM = "INDEPENDENTLY_OBTAINED_FROM"
    UNKNOWN_DEPENDENCY = "UNKNOWN_DEPENDENCY"


DEPENDENT_RELATION_TYPES = frozenset(
    {
        DependencyRelationType.DIRECTLY_DERIVED_FROM,
        DependencyRelationType.REPRODUCED_FROM,
        DependencyRelationType.SUMMARIZED_FROM,
        DependencyRelationType.INHERITED_FROM,
    }
)


@dataclass(frozen=True)
class EvidenceDependencyEdge:
    """Directed dependency edge: target_evidence_id depends on source_evidence_id."""

    source_evidence_id: str
    target_evidence_id: str
    relation_type: DependencyRelationType
    provenance_record: str = ""
    timestamp_or_event_id: Optional[str] = None
    uncertainty_note: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.source_evidence_id.strip() or not self.target_evidence_id.strip():
            raise ValidationError("source_evidence_id and target_evidence_id must be non-empty.")
        if self.source_evidence_id == self.target_evidence_id:
            raise ProvenanceError(
                f"Self-referential dependency edge on evidence '{self.source_evidence_id}'."
            )
        if (
            self.relation_type == DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM
            and not self.provenance_record.strip()
        ):
            raise ValidationError(
                "INDEPENDENTLY_OBTAINED_FROM requires an explicit non-empty provenance_record."
            )


class EvidenceDependencyGraph:
    """Directed acyclic graph G_E = (V_E, E_D) tracking direct and indirect evidence dependencies."""

    def __init__(self) -> None:
        self.evidence: Dict[str, EvidenceRecord] = {}
        self.edges: List[EvidenceDependencyEdge] = []
        self._outgoing: Dict[str, List[EvidenceDependencyEdge]] = defaultdict(list)
        self._incoming: Dict[str, List[EvidenceDependencyEdge]] = defaultdict(list)
        self._edge_keys: Set[Tuple[str, str, DependencyRelationType, str, Optional[str]]] = set()

    def add_evidence(self, ev: EvidenceRecord) -> None:
        if ev.evidence_id in self.evidence and self.evidence[ev.evidence_id] != ev:
            raise ProvenanceError(f"Conflicting duplicate evidence_id '{ev.evidence_id}'.")
        self.evidence[ev.evidence_id] = ev

    def add_dependency(self, edge: EvidenceDependencyEdge) -> None:
        if edge.source_evidence_id not in self.evidence:
            raise ProvenanceError(
                f"Dependency references unknown source_evidence_id '{edge.source_evidence_id}'."
            )
        if edge.target_evidence_id not in self.evidence:
            raise ProvenanceError(
                f"Dependency references unknown target_evidence_id '{edge.target_evidence_id}'."
            )
        key = (
            edge.source_evidence_id,
            edge.target_evidence_id,
            edge.relation_type,
            edge.provenance_record,
            edge.timestamp_or_event_id,
        )
        if key in self._edge_keys:
            return
        if self._is_reachable(edge.target_evidence_id, edge.source_evidence_id):
            raise ProvenanceError(
                f"Cyclic evidence dependency detected: '{edge.source_evidence_id}' -> '{edge.target_evidence_id}'."
            )
        self._edge_keys.add(key)
        self.edges.append(edge)
        self._outgoing[edge.source_evidence_id].append(edge)
        self._incoming[edge.target_evidence_id].append(edge)

    def _is_reachable(self, start: str, goal: str) -> bool:
        visited: Set[str] = set()
        q = deque([start])
        while q:
            cur = q.popleft()
            if cur == goal:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            for e in self._outgoing.get(cur, ()):
                if e.target_evidence_id not in visited:
                    q.append(e.target_evidence_id)
        return False

    def confirmed_ancestors(self, evidence_id: str, include_self: bool = True) -> Set[str]:
        """Return Anc(e): documented upstream evidence ancestors via dependent relations."""
        if evidence_id not in self.evidence:
            raise ProvenanceError(f"Unknown evidence_id '{evidence_id}'.")
        anc: Set[str] = {evidence_id} if include_self else set()
        visited: Set[str] = set()
        q = deque(
            e.source_evidence_id
            for e in self._incoming.get(evidence_id, ())
            if e.relation_type in DEPENDENT_RELATION_TYPES
        )
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            anc.add(cur)
            for e in self._incoming.get(cur, ()):
                if e.relation_type in DEPENDENT_RELATION_TYPES and e.source_evidence_id not in visited:
                    q.append(e.source_evidence_id)
        return anc

    def unknown_dependency_ancestors(self, evidence_id: str) -> Set[str]:
        """Return upstream evidence IDs connected via UNKNOWN_DEPENDENCY edges."""
        if evidence_id not in self.evidence:
            raise ProvenanceError(f"Unknown evidence_id '{evidence_id}'.")
        unknown_anc: Set[str] = set()
        visited: Set[str] = set()
        q = deque(
            (e.source_evidence_id, e.relation_type == DependencyRelationType.UNKNOWN_DEPENDENCY)
            for e in self._incoming.get(evidence_id, ())
            if e.relation_type != DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM
        )
        while q:
            cur, via_unknown = q.popleft()
            if (cur, via_unknown) in visited:
                continue
            visited.add((cur, via_unknown))
            if via_unknown:
                unknown_anc.add(cur)
            for e in self._incoming.get(cur, ()):
                if e.relation_type == DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM:
                    continue
                next_unknown = via_unknown or (e.relation_type == DependencyRelationType.UNKNOWN_DEPENDENCY)
                if (e.source_evidence_id, next_unknown) not in visited:
                    q.append((e.source_evidence_id, next_unknown))
        return unknown_anc

    def common_ancestors(self, ev_id_a: str, ev_id_b: str) -> Set[str]:
        """Compute C(e_a, e_b) = Anc(e_a) intersection Anc(e_b)."""
        return self.confirmed_ancestors(ev_id_a).intersection(self.confirmed_ancestors(ev_id_b))

    def trace_dependency_paths(self, evidence_id: str, max_depth: int = 16) -> Tuple[Tuple[str, ...], ...]:
        """Return deterministic upstream dependency paths starting from evidence_id."""
        if evidence_id not in self.evidence:
            raise ProvenanceError(f"Unknown evidence_id '{evidence_id}'.")
        paths: List[Tuple[str, ...]] = []
        stack: List[Tuple[str, Tuple[str, ...]]] = [(evidence_id, (evidence_id,))]
        while stack:
            cur, path = stack.pop()
            if len(path) > max_depth:
                paths.append(path)
                continue
            incoming = sorted(
                (
                    e
                    for e in self._incoming.get(cur, ())
                    if e.relation_type != DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM
                ),
                key=lambda e: (e.source_evidence_id, e.relation_type.value),
            )
            if not incoming:
                if len(path) > 1:
                    paths.append(path)
                continue
            for e in incoming:
                if e.source_evidence_id not in path:
                    stack.append((e.source_evidence_id, path + (e.source_evidence_id,)))
        return tuple(sorted(set(paths)))
