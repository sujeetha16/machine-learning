"""Claim & evidence provenance graph with shared-source, contradiction, and cycle detection."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple

from .errors import ProvenanceError
from .models import ClaimRecord, EdgeType, EvidenceRecord, ProvenanceEdge


class ProvenanceGraph:
    """Tracks claims, evidence, upstream/downstream lineage, shared origins, and contradictions."""

    def __init__(self) -> None:
        self.claims: Dict[str, ClaimRecord] = {}
        self.evidence: Dict[str, EvidenceRecord] = {}
        self.edges: List[ProvenanceEdge] = []
        self._outgoing: Dict[str, List[ProvenanceEdge]] = defaultdict(list)
        self._incoming: Dict[str, List[ProvenanceEdge]] = defaultdict(list)

    def add_evidence(self, ev: EvidenceRecord) -> None:
        if ev.evidence_id in self.evidence and self.evidence[ev.evidence_id] != ev:
            raise ProvenanceError(f"Conflicting duplicate evidence_id '{ev.evidence_id}'.")
        self.evidence[ev.evidence_id] = ev

    def add_claim(self, claim: ClaimRecord) -> None:
        if claim.claim_id in self.claims and self.claims[claim.claim_id] != claim:
            raise ProvenanceError(f"Conflicting duplicate claim_id '{claim.claim_id}'.")
        self.claims[claim.claim_id] = claim
        for ev_id in claim.evidence_ids:
            if ev_id not in self.evidence:
                raise ProvenanceError(f"Claim '{claim.claim_id}' references unknown evidence '{ev_id}'.")
            self.add_edge(ProvenanceEdge(ev_id, claim.claim_id, EdgeType.SUPPORTS, self.evidence[ev_id].origin_id))

    def add_edge(self, edge: ProvenanceEdge) -> None:
        if edge.source_node == edge.target_node:
            raise ProvenanceError(f"Self-referential circular edge on '{edge.source_node}'.")
        # Detect circular verification or derivation cycles
        if self._is_reachable(edge.target_node, edge.source_node):
            raise ProvenanceError(
                f"Circular dependency/verification detected: '{edge.source_node}' -> '{edge.target_node}'."
            )
        self.edges.append(edge)
        self._outgoing[edge.source_node].append(edge)
        self._incoming[edge.target_node].append(edge)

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
                if e.target_node not in visited:
                    q.append(e.target_node)
        return False

    def trace_upstream(self, node_id: str) -> List[str]:
        """Return upstream ancestor node IDs in BFS order."""
        visited: Set[str] = set()
        order: List[str] = []
        q = deque([e.source_node for e in self._incoming.get(node_id, ())])
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            order.append(cur)
            for e in self._incoming.get(cur, ()):
                if e.source_node not in visited:
                    q.append(e.source_node)
        return order

    def trace_downstream(self, node_id: str) -> List[str]:
        """Return downstream dependent node IDs in BFS order."""
        visited: Set[str] = set()
        order: List[str] = []
        q = deque([e.target_node for e in self._outgoing.get(node_id, ())])
        while q:
            cur = q.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            order.append(cur)
            for e in self._outgoing.get(cur, ()):
                if e.target_node not in visited:
                    q.append(e.target_node)
        return order

    def get_origin_families(self, claim_id: str) -> Set[str]:
        """Return distinct upstream evidence origin_ids (detects shared-source illusion)."""
        if claim_id not in self.claims:
            raise ProvenanceError(f"Unknown claim_id '{claim_id}'.")
        origins: Set[str] = set()
        for anc in self.trace_upstream(claim_id):
            if anc in self.evidence:
                origins.add(self.evidence[anc].origin_id)
        return origins

    def find_shared_origin_claims(self, claim_id: str) -> Dict[str, Set[str]]:
        """Identify other claims sharing upstream evidence origin_ids with claim_id."""
        my_origins = self.get_origin_families(claim_id)
        shared: Dict[str, Set[str]] = {}
        for other_id in self.claims:
            if other_id == claim_id:
                continue
            overlap = my_origins.intersection(self.get_origin_families(other_id))
            if overlap:
                shared[other_id] = overlap
        return shared

    def detect_contradictions(self, claim_id: str) -> List[Tuple[str, str]]:
        """Return (source_node, target_node) pairs involving CONTRADICTS edges on claim_id."""
        if claim_id not in self.claims:
            raise ProvenanceError(f"Unknown claim_id '{claim_id}'.")
        res: List[Tuple[str, str]] = []
        for e in list(self._incoming.get(claim_id, ())) + list(self._outgoing.get(claim_id, ())):
            if e.edge_type == EdgeType.CONTRADICTS:
                res.append((e.source_node, e.target_node))
        return res
