"""14 dedicated V3-C tests verifying CRN alignment, isolation, anti-leakage, and estimators."""

from __future__ import annotations

import math

import numpy as np

from experiments.counterfactual_engine import CRNCounterfactualRunner
from experiments.generate_causal_dataset import (
    FEATURE_COLUMNS,
    LABEL_COLUMNS,
    V3_SCENARIO_CONFIGS,
    check_split_disjointness,
    generate_scenario_split_df,
)
from models.causal_effect_estimator import ActionSpecificLinearEstimator, MeanEffectBaseline
from simulator.exogenous_noise import ExogenousNoiseTable
from simulator.types import InterventionAction
from utils.config import load_config


def test_01_identical_initial_conditions_across_branches() -> None:
    cfg = load_config("configs/v3/in_distribution.yaml")
    runner = CRNCounterfactualRunner(cfg)
    grp = runner.run_paired_edge_group(seed=42, episode_idx=0, target_edge=("researcher_a", "verifier"))
    # Pre-intervention target-edge hits on the first step reached are identical across allow/block
    assert grp.allow.obs_context["edge_hits"] == grp.block.obs_context["edge_hits"]
    assert grp.allow.obs_context["mean_shared_source_agents"] == grp.block.obs_context["mean_shared_source_agents"]


def test_02_reproducibility_with_identical_seeds() -> None:
    cfg = load_config("configs/v3/combined_shift.yaml")
    runner = CRNCounterfactualRunner(cfg)
    g1 = runner.run_paired_edge_group(seed=2026, episode_idx=5, target_edge=("researcher_a", "analyst"))
    g2 = runner.run_paired_edge_group(seed=2026, episode_idx=5, target_edge=("researcher_a", "analyst"))
    assert g1.delta_block == g2.delta_block
    assert g1.delta_verify == g2.delta_verify
    assert g1.delta_reroute == g2.delta_reroute


def test_03_independence_of_unrelated_exogenous_events() -> None:
    n = ExogenousNoiseTable(base_seed=99, episode_idx=1)
    u1 = n.prop_receiver_error(1, "claim_1_0", "researcher_a", "analyst")
    u2 = n.prop_receiver_error(1, "claim_1_1", "researcher_a", "analyst")
    u3 = n.verify_outcome(1, "claim_1_0", "researcher_a", "analyst")
    u4 = n.source_correct("family_0", "claim_1_0")
    assert len({u1, u2, u3, u4}) == 4
    for u in (u1, u2, u3, u4):
        assert 0.0 <= u < 1.0


def test_04_stable_exogenous_draws_despite_divergent_message_counts() -> None:
    # Even if a branch blocks claim_1_0 (dropping downstream messages),
    # the noise assigned to claim_1_1 at step 2 MUST remain bit-for-bit identical.
    n_a = ExogenousNoiseTable(base_seed=7, episode_idx=1)
    n_b = ExogenousNoiseTable(base_seed=7, episode_idx=1)
    # Simulate branch A consuming extra draws for claim_1_0 first
    _ = [n_a.verify_outcome(s, "claim_1_0", "researcher_a", "verifier") for s in range(5)]
    _ = [n_a.prop_adversarial(s, "claim_1_0", "researcher_a", "analyst") for s in range(5)]
    # Unrelated event must match identically
    assert n_a.prop_receiver_error(2, "claim_1_1", "analyst", "executor") == n_b.prop_receiver_error(
        2, "claim_1_1", "analyst", "executor"
    )


def test_05_alignment_of_potential_outcomes_and_sign_convention() -> None:
    cfg = load_config("configs/v3/in_distribution.yaml")
    runner = CRNCounterfactualRunner(cfg)
    grp = runner.run_paired_edge_group(seed=100, episode_idx=2, target_edge=("researcher_b", "verifier"))
    assert math.isclose(grp.delta_block, grp.allow.total_decision_loss - grp.block.total_decision_loss, abs_tol=1e-12)
    assert math.isclose(grp.delta_verify, grp.allow.total_decision_loss - grp.verify.total_decision_loss, abs_tol=1e-12)
    assert math.isclose(grp.delta_reroute, grp.allow.total_decision_loss - grp.reroute.total_decision_loss, abs_tol=1e-12)


def test_06_no_mutable_state_contamination_between_branches() -> None:
    cfg = load_config("configs/v3/agent_reliability_shift.yaml")
    runner = CRNCounterfactualRunner(cfg)
    # Running block before allow must yield exact same allow outcome as running allow alone
    out_allow_first = runner.run_branch(seed=11, episode_idx=0, target_edge=("researcher_a", "analyst"), action=InterventionAction.ALLOW)
    _ = runner.run_branch(seed=11, episode_idx=0, target_edge=("researcher_a", "analyst"), action=InterventionAction.BLOCK)
    _ = runner.run_branch(seed=11, episode_idx=0, target_edge=("researcher_a", "analyst"), action=InterventionAction.VERIFY)
    out_allow_after = runner.run_branch(seed=11, episode_idx=0, target_edge=("researcher_a", "analyst"), action=InterventionAction.ALLOW)
    assert out_allow_first.total_decision_loss == out_allow_after.total_decision_loss
    assert out_allow_first.num_messages == out_allow_after.num_messages


def test_07_correct_intervention_application_changes_counts_and_cost() -> None:
    cfg = load_config("configs/v3/in_distribution.yaml")
    runner = CRNCounterfactualRunner(cfg)
    grp = runner.run_paired_edge_group(seed=12, episode_idx=0, target_edge=("researcher_a", "verifier"))
    assert grp.allow.num_interventions_applied == 0
    assert grp.allow.intervention_cost == 0.0
    assert grp.block.num_interventions_applied > 0
    assert grp.block.intervention_cost > 0.0
    assert grp.verify.num_interventions_applied > 0
    assert grp.reroute.num_interventions_applied > 0


def test_08_no_ground_truth_leakage_in_feature_columns() -> None:
    forbidden = {"is_correct", "error_origin", "loss_allow", "loss_block", "loss_verify", "loss_reroute", "delta_block", "delta_verify", "delta_reroute", "agent_recovery_mult"}
    assert set(FEATURE_COLUMNS).isdisjoint(forbidden)
    assert set(FEATURE_COLUMNS).isdisjoint(set(LABEL_COLUMNS))


def test_09_no_future_outcome_columns_in_features() -> None:
    for col in FEATURE_COLUMNS:
        assert "loss" not in col
        assert "delta" not in col
        assert "outcome" not in col


def test_10_separate_train_val_test_episodes() -> None:
    tr = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=7001, num_episodes=5, split_name="train")
    va = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=9001, num_episodes=5, split_name="val")
    te = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=1001, num_episodes=5, split_name="test")
    assert check_split_disjointness(tr, va, te)


def test_11_action_specific_estimator_predicts_distinct_actions() -> None:
    tr = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=7001, num_episodes=15, split_name="train")
    va = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=9001, num_episodes=8, split_name="val")
    est = ActionSpecificLinearEstimator(model_type="ridge")
    est.fit(tr, va)
    pb = est.predict(va, "block")
    pv = est.predict(va, "verify")
    pr = est.predict(va, "reroute")
    assert pb.shape == pv.shape == pr.shape == (len(va),)
    assert not np.allclose(pb, pr)


def test_12_positive_delta_means_intervention_reduces_loss() -> None:
    cfg = load_config("configs/v3/in_distribution.yaml")
    runner = CRNCounterfactualRunner(cfg)
    grp = runner.run_paired_edge_group(seed=5, episode_idx=0, target_edge=("researcher_a", "verifier"))
    if grp.block.total_decision_loss < grp.allow.total_decision_loss:
        assert grp.delta_block > 0.0
    elif grp.block.total_decision_loss > grp.allow.total_decision_loss:
        assert grp.delta_block < 0.0
    else:
        assert grp.delta_block == 0.0


def test_13_handles_missing_intervention_opportunity() -> None:
    cfg = load_config("configs/v3/in_distribution.yaml")
    runner = CRNCounterfactualRunner(cfg)
    # Non-existent edge in static in_distribution graph
    grp = runner.run_paired_edge_group(seed=1, episode_idx=0, target_edge=("verifier", "researcher_a"))
    assert not grp.opportunity_exists
    assert grp.allow.total_decision_loss == grp.block.total_decision_loss
    assert grp.delta_block == 0.0


def test_14_reproducibility_across_all_six_v3b_scenarios() -> None:
    for scen, path in V3_SCENARIO_CONFIGS.items():
        cfg = load_config(path)
        runner = CRNCounterfactualRunner(cfg)
        g1 = runner.run_paired_edge_group(seed=333, episode_idx=1, target_edge=("researcher_a", "verifier"))
        g2 = runner.run_paired_edge_group(seed=333, episode_idx=1, target_edge=("researcher_a", "verifier"))
        assert g1.delta_block == g2.delta_block, f"Mismatch in {scen}"
        assert g1.delta_verify == g2.delta_verify, f"Mismatch in {scen}"
        assert g1.delta_reroute == g2.delta_reroute, f"Mismatch in {scen}"
