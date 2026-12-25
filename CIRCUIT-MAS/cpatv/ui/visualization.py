"""Interactive Neural Intelligence Canvas (Plotly + NetworkX) for CIRCUIT-MAS v0.5."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import plotly.graph_objects as go

from cpatv import DependencyRelationType, EdgeType

from .services import trace_entity_lineage
from .state import CPATVWorkspaceState

_EDGE_STYLE: Dict[str, Tuple[str, str]] = {
    DependencyRelationType.DIRECTLY_DERIVED_FROM.value: ("#22d3ee", "solid"),
    DependencyRelationType.REPRODUCED_FROM.value: ("#f59e0b", "dash"),
    DependencyRelationType.SUMMARIZED_FROM.value: ("#8b5cf6", "dot"),
    DependencyRelationType.INHERITED_FROM.value: ("#f472b6", "dashdot"),
    DependencyRelationType.INDEPENDENTLY_OBTAINED_FROM.value: ("#14b8a6", "solid"),
    DependencyRelationType.UNKNOWN_DEPENDENCY.value: ("#ef4444", "dot"),
    EdgeType.SUPPORTS.value: ("#3b82f6", "solid"),
    EdgeType.CONTRADICTS.value: ("#ef4444", "dash"),
    EdgeType.DERIVED_FROM.value: ("#8b5cf6", "solid"),
    EdgeType.INHERITED_FROM.value: ("#f472b6", "dashdot"),
    "SUBMITTED_BY": ("#475569", "dot"),
    "VERIFICATION_PLANNED": ("#8b5cf6", "dash"),
}


def build_evidence_network_figure(
    state: CPATVWorkspaceState,
    selected_node_id: Optional[str] = None,
    include_types: Optional[Sequence[str]] = None,
    highlight_mode: str = "None",
    height: int = 560,
) -> go.Figure:
    """Build an interactive Neural Intelligence Canvas strictly from live CPATV backend state."""
    allowed = set(include_types) if include_types is not None else {"Agent", "Claim", "Evidence", "Verifier"}
    g = nx.DiGraph()

    if "Agent" in allowed:
        for aid, ident in state.registry._agents.items():
            g.add_node(
                f"agent:{aid}",
                raw_id=aid,
                kind="Agent",
                label=aid,
                hover=f"Agent: {aid}<br>Provider: {ident.provider}<br>Auth: HMAC Active",
            )

    unknown_ev_ids: Set[str] = set()
    if "Evidence" in allowed:
        for ev_id, ev in state.provenance_graph.evidence.items():
            is_unk = (
                ev.origin_id.strip().lower() in {"", "unknown", "unspecified", "none", "n/a"}
                or not ev.is_independent_source
            )
            if is_unk:
                unknown_ev_ids.add(ev_id)
            g.add_node(
                ev_id,
                raw_id=ev_id,
                kind="Evidence (Unknown Origin)" if is_unk else "Evidence",
                label=ev_id,
                hover=(
                    f"Evidence: {ev_id}<br>Origin: {ev.origin_id}<br>"
                    f"Prior: {ev.reliability_prior:.2f}<br>Summary: {ev.content_summary}"
                ),
            )

    if "Claim" in allowed:
        for cid, cl in state.provenance_graph.claims.items():
            dec = state.controller.decisions.get(cid)
            act_str = dec.action.value if dec else "UNDER_ANALYSIS"
            rep = state.last_reports.get(cid)
            cls_str = rep.classification.value if rep else "UNANALYZED"
            g.add_node(
                cid,
                raw_id=cid,
                kind="Claim",
                label=cid,
                hover=(
                    f"Claim: {cid}<br>Author: {cl.author_agent_id}<br>"
                    f"Provenance: {cls_str}<br>Decision: {act_str}"
                ),
            )
            agent_node = f"agent:{cl.author_agent_id}"
            if agent_node in g:
                g.add_edge(agent_node, cid, rel="SUBMITTED_BY")

    if "Verifier" in allowed:
        for v in state.verifiers:
            v_node = f"verifier:{v.verifier_id}"
            g.add_node(
                v_node,
                raw_id=v.verifier_id,
                kind="Verifier",
                label=v.verifier_id,
                hover=f"Verifier: {v.verifier_id}<br>Origin Family: {v.origin_family}<br>Cost: {v.cost:.2f}",
            )
            for cid, plan in state.last_plans.items():
                if cid in g and any(sv.verifier_id == v.verifier_id for sv in plan.selected_verifiers):
                    g.add_edge(v_node, cid, rel="VERIFICATION_PLANNED")

    for pe in state.provenance_graph.edges:
        if pe.source_node in g and pe.target_node in g:
            g.add_edge(pe.source_node, pe.target_node, rel=pe.edge_type.value)

    for de in state.dependency_graph.edges:
        if de.source_evidence_id in g and de.target_evidence_id in g:
            g.add_edge(de.source_evidence_id, de.target_evidence_id, rel=de.relation_type.value)

    fig = go.Figure()
    if g.number_of_nodes() == 0:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#070b14",
            plot_bgcolor="#070b14",
            annotations=[
                dict(
                    text="Neural Nexus empty — load the Demo Scenario or register entities in Mission Control.",
                    showarrow=False,
                    font=dict(color="#94a3b8", size=13),
                )
            ],
            height=height,
        )
        return fig

    # Compute highlighted raw IDs based on mode
    highlighted_ids: Set[str] = set()
    if selected_node_id:
        highlighted_ids.add(selected_node_id)
        if highlight_mode in ("Upstream Trace", "Downstream Trace"):
            lineage = trace_entity_lineage(state, selected_node_id)
            if highlight_mode == "Upstream Trace":
                highlighted_ids.update(lineage["upstream"])
            else:
                highlighted_ids.update(lineage["downstream"])
    if highlight_mode == "Shared-Origin Highlight":
        for rep in state.last_reports.values():
            if rep.classification.value == "CONFIRMED_SHARED_ORIGIN":
                highlighted_ids.add(rep.claim_id)
                highlighted_ids.update(rep.all_ancestor_evidence_ids)
    elif highlight_mode == "Unknown-Provenance Highlight":
        highlighted_ids.update(unknown_ev_ids)
        for rep in state.last_reports.values():
            if rep.classification.value in ("POSSIBLE_SHARED_ORIGIN", "INSUFFICIENT_PROVENANCE"):
                highlighted_ids.add(rep.claim_id)

    pos = nx.spring_layout(g, seed=42, k=1.35 / max(1, g.number_of_nodes() ** 0.5))

    edges_by_rel: Dict[str, List[Tuple[str, str]]] = {}
    for u, v, data in g.edges(data=True):
        edges_by_rel.setdefault(data.get("rel", "SUPPORTS"), []).append((u, v))

    for rel, pairs in sorted(edges_by_rel.items()):
        color, dash = _EDGE_STYLE.get(rel, ("#64748b", "solid"))
        xs: List[Optional[float]] = []
        ys: List[Optional[float]] = []
        for u, v in pairs:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            xs.extend([x0, x1, None])
            ys.extend([y0, y1, None])
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(width=2, color=color, dash=dash),
                name=rel,
                hoverinfo="none",
            )
        )

    kind_styles = {
        "Agent": ("#64748b", "square", 14),
        "Evidence": ("#14b8a6", "circle", 16),
        "Evidence (Unknown Origin)": ("#ef4444", "diamond", 18),
        "Claim": ("#3b82f6", "hexagon", 19),
        "Verifier": ("#8b5cf6", "triangle-up", 15),
    }
    for kind, (color, symbol, size) in kind_styles.items():
        nodes = [n for n, d in g.nodes(data=True) if d.get("kind") == kind]
        if not nodes:
            continue
        line_colors = [
            "#facc15"
            if g.nodes[n].get("raw_id") == selected_node_id
            else ("#f59e0b" if g.nodes[n].get("raw_id") in highlighted_ids else "#0f172a")
            for n in nodes
        ]
        line_widths = [
            3.2 if g.nodes[n].get("raw_id") == selected_node_id else (2.5 if g.nodes[n].get("raw_id") in highlighted_ids else 1.5)
            for n in nodes
        ]
        fig.add_trace(
            go.Scatter(
                x=[pos[n][0] for n in nodes],
                y=[pos[n][1] for n in nodes],
                mode="markers+text",
                text=[g.nodes[n]["label"] for n in nodes],
                textposition="top center",
                textfont=dict(color="#e2e8f0", size=11),
                hovertext=[g.nodes[n]["hover"] for n in nodes],
                hoverinfo="text",
                name=kind,
                marker=dict(
                    size=size,
                    color=color,
                    symbol=symbol,
                    line=dict(color=line_colors, width=line_widths),
                ),
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#070b14",
        plot_bgcolor="#070b14",
        dragmode="pan",
        margin=dict(l=10, r=10, t=36, b=10),
        height=height,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(size=10, color="#cbd5e1"),
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig
