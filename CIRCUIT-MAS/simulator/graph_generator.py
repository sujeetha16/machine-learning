"""Temporal directed communication graph generator G_t = (V, E_t)."""

from __future__ import annotations

import networkx as nx
import numpy as np

from simulator.agent import DEFAULT_AGENTS
from simulator.dynamic_config import DynamicTopologyConfig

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


def validate_graph_structure(graph: nx.DiGraph) -> bool:
    """Validate that a communication graph has valid agent nodes and no self-loops."""
    if not isinstance(graph, nx.DiGraph):
        return False
    valid_nodes = set(DEFAULT_AGENTS)
    for node in graph.nodes:
        if node not in valid_nodes:
            return False
    for u, v in graph.edges:
        if u == v or u not in valid_nodes or v not in valid_nodes:
            return False
    return True


def apply_dynamic_topology_rules(
    graph: nx.DiGraph,
    step: int,
    topo_cfg: DynamicTopologyConfig,
) -> nx.DiGraph:
    """Apply deterministic step-indexed edge additions, removals, and agent outages."""
    g = graph.copy()
    valid_nodes = set(DEFAULT_AGENTS)

    for u, v in topo_cfg.extra_edges_at_step.get(step, ()):
        if u in valid_nodes and v in valid_nodes and u != v:
            g.add_edge(u, v)

    for u, v in topo_cfg.remove_edges_at_step.get(step, ()):
        if g.has_edge(u, v):
            g.remove_edge(u, v)

    if topo_cfg.outage_agent is not None and step in topo_cfg.outage_steps:
        out_agent = topo_cfg.outage_agent
        if out_agent in g:
            g.remove_edges_from(list(g.in_edges(out_agent)))
            g.remove_edges_from(list(g.out_edges(out_agent)))

    if not validate_graph_structure(g):
        raise ValueError(f"Dynamic topology transition at step {step} produced an invalid graph.")
    return g


def downstream_path_count_to_executor(graph: nx.DiGraph, node: str) -> int:
    """Count simple directed paths from `node` to `executor` as a structural risk proxy."""
    if node == "executor" or node not in graph or "executor" not in graph:
        return 1
    try:
        return max(1, sum(1 for _ in nx.all_simple_paths(graph, node, "executor", cutoff=5)))
    except nx.NetworkXError:
        return 1
