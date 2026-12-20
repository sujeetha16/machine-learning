"""Unit tests for V3-C.2 interaction estimators, decision metrics, and structural OOD."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from experiments.generate_causal_dataset import V3_SCENARIO_CONFIGS, generate_scenario_split_df
from models.interaction_causal_estimators import (
    StructuralOODDetector,
    V3C2CausalEstimator,
    build_base_matrix,
    build_interaction_matrix,
    compute_decision_metrics,
)


def test_interaction_matrix_expands_27_base_features() -> None:
    df = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=1, num_episodes=4, split_name="t")
    xb = build_base_matrix(df)
    xi = build_interaction_matrix(df)
    assert xb.shape[1] == 27
    assert xi.shape[1] == 27 + 7 + 7 * 7


def test_decision_metrics_allow_optimal_edge_case() -> None:
    df = pd.DataFrame(
        {
            "delta_block": [-0.10, 0.20],
            "delta_verify": [-0.05, 0.05],
            "delta_reroute": [-0.02, 0.01],
        }
    )
    preds = {
        "block": np.array([-0.08, 0.18]),
        "verify": np.array([-0.04, 0.02]),
        "reroute": np.array([-0.01, 0.00]),
    }
    dm = compute_decision_metrics(df, preds)
    assert math.isclose(dm["best_action_accuracy"], 1.0, abs_tol=1e-12)
    assert math.isclose(dm["policy_regret"], 0.0, abs_tol=1e-12)
    assert math.isclose(dm["allow_optimal_accuracy"], 1.0, abs_tol=1e-12)
    assert math.isclose(dm["incorrect_intervention_rate"], 0.0, abs_tol=1e-12)


def test_structural_ood_detects_topology_shift_strongly() -> None:
    tr = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=7001, num_episodes=10, split_name="tr")
    te_in = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=1001, num_episodes=10, split_name="te")
    te_topo = generate_scenario_split_df(V3_SCENARIO_CONFIGS["topology_shift"], seed=1001, num_episodes=10, split_name="te")

    det = StructuralOODDetector()
    det.fit(tr)
    rate_in = float(np.mean(det.detect_structural(te_in)))
    rate_topo = float(np.mean(det.detect_structural(te_topo)))
    assert rate_topo > rate_in


def test_interaction_ridge_fits_and_predicts() -> None:
    tr = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=7001, num_episodes=8, split_name="tr")
    va = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=9001, num_episodes=5, split_name="va")
    est = V3C2CausalEstimator("interaction_ridge")
    est.fit(tr, va)
    pred = est.predict(va, "block")
    assert pred.shape == (len(va),)
    assert np.all(np.isfinite(pred))
