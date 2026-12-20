"""Temporal directed communication graph generator G_t = (V, E_t)."""

from __future__ import annotations

import networkx as nx
import numpy as np

from simulator.agent import DEFAULT_AGENTS

# Base directed multi-agent information-flow topology
BASE_EDGES: tuple[tuple[str, str], ...] = (
    ("planner", "researcher_a"),
    ("planner", "researcher_b"),
    ("researcher_a", "analyst"),
    ("researcher_b", "analyst"),
    ("researcher_a", "verifier"),
    ("researcher_b", "verifier"),
    ("analyst", "verifier"),
    ("verifier", "executor"),
    ("analyst", "executor"),
)


def build_base_graph() -> nx.DiGraph:
    """Create the default six-agent directed communication graph."""
    g = nx.DiGraph()
    for node in DEFAULT_AGENTS:
        g.add_node(node)
    g.add_edges_from(BASE_EDGES)
    return g


def sample_temporal_graph(
    step: int,
    rng: np.random.Generator,
    dynamic_topology: bool = False,
    rewire_prob: float = 0.0,
) -> nx.DiGraph:
    """Return G_t = (V, E_t) for step t, optionally adding dynamic shortcut/backup edges."""
    g = build_base_graph()
    if not dynamic_topology or rewire_prob <= 0.0:
        return g

    # Optional dynamic edges that introduce shifting correlated pathways
    candidate_dynamic_edges = [
        ("researcher_a", "researcher_b"),
        ("researcher_b", "researcher_a"),
        ("researcher_a", "executor"),
        ("researcher_b", "executor"),
    ]
    for u, v in candidate_dynamic_edges:
        if rng.random() < rewire_prob:
            g.add_edge(u, v)

    # Occasionally drop one non-critical redundant edge while preserving reachability
    if step > 0 and rng.random() < rewire_prob * 0.5:
        removable = ("researcher_b", "verifier")
        if g.has_edge(*removable):
            g.remove_edge(*removable)

    return g


def downstream_path_count_to_executor(graph: nx.DiGraph, node: str) -> int:
    """Count simple directed paths from `node` to `executor` as a structural risk proxy."""
    if node == "executor" or node not in graph or "executor" not in graph:
        return 1
    try:
        return max(1, sum(1 for _ in nx.all_simple_paths(graph, node, "executor", cutoff=5)))
    except nx.NetworkXError:
        return 1
