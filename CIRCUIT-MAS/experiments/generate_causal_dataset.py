"""Reproducible paired counterfactual dataset generator for CIRCUIT-MAS V3-C.

Guarantees:
1. Strict disjoint seeds across train / val / test (no episode or paired group crosses splits).
2. Observable feature columns contain ZERO ground-truth correctness or outcome fields.
3. Ground-truth intervention-effect labels (delta_block, delta_verify, delta_reroute)
   are stored separately for training and evaluation only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from experiments.counterfactual_engine import CRNCounterfactualRunner
from simulator.graph_generator import BASE_EDGES
from utils.config import load_config

V3_SCENARIO_CONFIGS: dict[str, str] = {
    "in_distribution": "configs/v3/in_distribution.yaml",
    "source_reliability_shift": "configs/v3/source_reliability_shift.yaml",
    "shared_source_dependence_shift": "configs/v3/shared_source_dependence_shift.yaml",
    "topology_shift": "configs/v3/topology_shift.yaml",
    "agent_reliability_shift": "configs/v3/agent_reliability_shift.yaml",
    "combined_shift": "configs/v3/combined_shift.yaml",
}

CANDIDATE_EDGES: tuple[tuple[str, str], ...] = tuple(
    e for e in BASE_EDGES if e[0] != "planner"
)

# Strictly observable pre-intervention feature columns (NO ground truth!)
FEATURE_COLUMNS: tuple[str, ...] = (
    "edge_hits",
    "mean_step",
    "mean_depth",
    "mean_shared_source_agents",
    "mean_agreeing_messages",
    "mean_distinct_sources",
    "mean_path_risk_degree",
    "receiver_is_executor",
    "receiver_is_verifier",
    "sender_is_researcher_a",
    "sender_is_researcher_b",
    "sender_is_analyst",
    "sender_is_verifier",
    "src_frac_family_0",
    "src_frac_family_1",
    "src_frac_family_2",
)

# V3-C.1 strictly observable topology-aware feature extensions (zero ground truth!)
TOPOLOGY_FEATURE_COLUMNS: tuple[str, ...] = (
    "sender_in_degree",
    "sender_out_degree",
    "receiver_in_degree",
    "receiver_out_degree",
    "graph_num_edges",
    "shortcut_res_a_exec_exists",
    "shortcut_res_b_exec_exists",
    "res_b_verifier_exists",
    "outage_detected",
    "alt_paths_from_sender",
    "shortest_path_receiver_exec",
)

EXTENDED_FEATURE_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + TOPOLOGY_FEATURE_COLUMNS

LABEL_COLUMNS: tuple[str, ...] = (
    "delta_block",
    "delta_verify",
    "delta_reroute",
)


def generate_scenario_split_df(
    config_path: str | Path,
    seed: int,
    num_episodes: int,
    split_name: str,
    scenario_name: str | None = None,
    edges: tuple[tuple[str, str], ...] = CANDIDATE_EDGES,
) -> pd.DataFrame:
    """Generate a paired counterfactual DataFrame for one (scenario, split)."""
    cfg = load_config(config_path)
    runner = CRNCounterfactualRunner(cfg)
    scen = scenario_name or runner.scenario_name

    rows: list[dict[str, Any]] = []
    for ep in range(num_episodes):
        for edge in edges:
            res = runner.run_paired_edge_group(seed=seed, episode_idx=ep, target_edge=edge)
            if not res.opportunity_exists:
                continue
            row: dict[str, Any] = {
                "split": split_name,
                "scenario": scen,
                "seed": int(seed),
                "episode_idx": int(ep),
                "edge": f"{edge[0]}->{edge[1]}",
                "sender_id": edge[0],
                "receiver_id": edge[1],
            }
            for col in EXTENDED_FEATURE_COLUMNS:
                row[col] = float(res.observable_features.get(col, 0.0))
            # Ground-truth labels (NEVER used as input features!)
            row["loss_allow"] = res.allow.total_decision_loss
            row["loss_block"] = res.block.total_decision_loss
            row["loss_verify"] = res.verify.total_decision_loss
            row["loss_reroute"] = res.reroute.total_decision_loss
            row["delta_block"] = res.delta_block
            row["delta_verify"] = res.delta_verify
            row["delta_reroute"] = res.delta_reroute
            row["cost_block"] = res.block.intervention_cost
            row["cost_verify"] = res.verify.intervention_cost
            row["cost_reroute"] = res.reroute.intervention_cost
            rows.append(row)

    return pd.DataFrame(rows)


def check_split_disjointness(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> bool:
    """Verify no (seed, episode_idx) pair crosses train, validation, or test splits."""
    s_tr = set(zip(train_df["seed"], train_df["episode_idx"]))
    s_va = set(zip(val_df["seed"], val_df["episode_idx"]))
    s_te = set(zip(test_df["seed"], test_df["episode_idx"]))
    return s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)
