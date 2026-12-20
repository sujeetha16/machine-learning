"""Tests for calibration metrics, risk estimators, controllers, and Holm-Bonferroni."""

from __future__ import annotations

import numpy as np

from controller.baselines import NoInterventionController
from controller.greedy_controller import GreedyRiskAwareController
from controller.optimization_controller import BudgetedOptimizationController
from experiments.evaluate import empirical_cvar, holm_bonferroni
from models.calibration import brier_score, expected_calibration_error
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.propagation_engine import PropagationEngine
from utils.config import load_config


def test_calibration_metrics_bounds() -> None:
    y = np.array([0.0, 1.0, 0.0, 1.0])
    perfect = np.array([0.0, 1.0, 0.0, 1.0])
    assert brier_score(y, perfect) == 0.0
    assert expected_calibration_error(y, perfect) == 0.0


def test_cvar_and_holm_bonferroni() -> None:
    vals = [0.0, 0.1, 0.2, 0.5, 1.0]
    assert empirical_cvar(vals, alpha=0.80) >= 0.5
    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert 0.0 <= adj["a"] <= adj["b"] <= adj["c"] <= 1.0


def test_models_and_controllers_run_end_to_end() -> None:
    cfg = load_config("configs/baselines.yaml")
    engine = PropagationEngine(cfg)
    base = NoInterventionController()
    train_logs = []
    for i in range(25):
        train_logs.extend(engine.run_episode(base, seed=900, episode_idx=i).step_logs)

    est = DependenceAwareRiskEstimator(use_provenance=True, use_dependence=True)
    est.fit_from_logs(train_logs)
    gmodel = GraphRiskModel(source_vocab=tuple(sorted(cfg["source_family_error_probs"].keys())))
    gmodel.fit_from_logs(train_logs)

    greedy = GreedyRiskAwareController(
        risk_estimator=est,
        intervention_costs=cfg["intervention_costs"],
        lambda_cost=0.20,
    )
    opt = BudgetedOptimizationController(
        risk_estimator=est,
        graph_model=gmodel,
        intervention_costs=cfg["intervention_costs"],
        max_budget=float(cfg["max_budget_per_episode"]),
    )
    r_greedy = engine.run_episode(greedy, seed=42, episode_idx=0)
    r_opt = engine.run_episode(opt, seed=42, episode_idx=0)
    assert r_greedy.num_messages > 0
    assert r_opt.total_intervention_cost <= float(cfg["max_budget_per_episode"]) + 1e-9
