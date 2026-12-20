"""Unit tests for V3-C.1 topology-aware pre-intervention features and generalization."""

from __future__ import annotations

from experiments.counterfactual_engine import CRNCounterfactualRunner
from experiments.generate_causal_dataset import (
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    LABEL_COLUMNS,
    TOPOLOGY_FEATURE_COLUMNS,
)
from utils.config import load_config


def test_topology_features_are_observable_and_leak_free() -> None:
    assert set(EXTENDED_FEATURE_COLUMNS) == set(FEATURE_COLUMNS) | set(TOPOLOGY_FEATURE_COLUMNS)
    assert set(EXTENDED_FEATURE_COLUMNS).isdisjoint(set(LABEL_COLUMNS))
    for col in TOPOLOGY_FEATURE_COLUMNS:
        assert "is_correct" not in col
        assert "loss" not in col
        assert "delta" not in col
        assert "recovery" not in col


def test_topology_features_detect_shortcut_and_outage() -> None:
    cfg_in = load_config("configs/v3/in_distribution.yaml")
    cfg_topo = load_config("configs/v3/topology_shift.yaml")
    r_in = CRNCounterfactualRunner(cfg_in)
    r_topo = CRNCounterfactualRunner(cfg_topo)

    g_in = r_in.run_paired_edge_group(seed=10, episode_idx=0, target_edge=("researcher_a", "verifier"))
    g_topo = r_topo.run_paired_edge_group(seed=10, episode_idx=0, target_edge=("researcher_a", "verifier"))

    assert g_in.observable_features["shortcut_res_a_exec_exists"] == 0.0
    assert g_topo.observable_features["shortcut_res_a_exec_exists"] > 0.0
    assert g_in.observable_features["sender_out_degree"] < g_topo.observable_features["sender_out_degree"]
