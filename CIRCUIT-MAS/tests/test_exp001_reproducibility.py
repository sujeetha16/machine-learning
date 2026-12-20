"""Reproducibility tests for Experiment 001 paired-seed simulations."""

from __future__ import annotations

from experiments.run_simulation import run_experiment_001


def test_exp001_exact_reproducibility() -> None:
    r1 = run_experiment_001("configs/exp001_single_injection.yaml", output_dir=None)
    r2 = run_experiment_001("configs/exp001_single_injection.yaml", output_dir=None)
    assert r1["scenario_a_no_intervention"] == r2["scenario_a_no_intervention"]
    assert r1["scenario_b_targeted_block"] == r2["scenario_b_targeted_block"]
    assert r1["paired_delta_a_minus_b"] == r2["paired_delta_a_minus_b"]


def test_exp001_targeted_block_incurs_cost_and_changes_propagation() -> None:
    report = run_experiment_001("configs/exp001_single_injection.yaml", output_dir=None)
    a = report["scenario_a_no_intervention"]
    b = report["scenario_b_targeted_block"]
    assert a["intervention_cost"]["mean"] == 0.0
    assert b["intervention_cost"]["mean"] > 0.0
    assert b["error_propagation_rate"]["mean"] <= a["error_propagation_rate"]["mean"]
