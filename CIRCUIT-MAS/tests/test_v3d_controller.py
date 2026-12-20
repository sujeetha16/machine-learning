"""Unit and integration tests for V3-D DynamicCausalController and EWMAReliabilityTracker."""

from __future__ import annotations

from dataclasses import fields

from controller.dynamic_causal_controller import DynamicCausalController, _obs_to_online_row
from controller.ewma_tracker import EWMAReliabilityTracker
from experiments.generate_causal_dataset import V3_SCENARIO_CONFIGS, generate_scenario_split_df
from models.interaction_causal_estimators import StructuralOODDetector, V3C2CausalEstimator
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation, InterventionAction, VerificationStatus
from utils.config import load_config


def test_ewma_tracker_updates_and_flags_drift() -> None:
    tr = EWMAReliabilityTracker(alpha=0.5, baseline_anomaly_rate=0.15, drift_threshold=0.20)
    assert not tr.is_drift_detected("researcher_a", "family_0")
    tr.observe_feedback("researcher_a", "family_0", VerificationStatus.VERIFIED_INVALID)
    assert tr.is_drift_detected("researcher_a", "family_0")
    tr.reset_episode()
    assert not tr.is_drift_detected("researcher_a", "family_0")


def test_online_row_contains_no_ground_truth_or_future_fields() -> None:
    obs = AgentObservation(
        message_id="m1",
        claim_id="c1",
        sender_id="researcher_a",
        receiver_id="verifier",
        source_id="family_1",
        parent_message_id="m0",
        step=2,
        verification_status=VerificationStatus.UNVERIFIED,
        ancestry_depth=2,
        shared_source_agent_count=2,
        same_claim_agreeing_messages=3,
        distinct_sources_for_claim=1,
        path_risk_degree=1,
    )
    df_row = _obs_to_online_row(obs, ("family_0", "family_1", "family_2"))
    for bad in ("is_correct", "error_origin", "loss_allow", "delta_block", "agent_recovery_mult"):
        assert bad not in df_row.columns
    assert {f.name for f in fields(AgentObservation)}.isdisjoint({"is_correct", "error_origin", "ground_truth"})


def test_v3d_controller_deterministic_and_budget_safe() -> None:
    tr = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=7001, num_episodes=10, split_name="tr")
    va = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=9001, num_episodes=5, split_name="va")
    est = V3C2CausalEstimator("interaction_ridge")
    est.fit(tr, va)
    det = StructuralOODDetector()
    det.fit(tr)

    cfg = load_config("configs/v3/combined_shift.yaml")
    eng = PropagationEngine(cfg)
    ctrl = DynamicCausalController(
        causal_estimator=est,
        ood_detector=det,
        intervention_costs=cfg["intervention_costs"],
        lambda_cost=0.20,
    )
    r1 = eng.run_episode(ctrl, seed=42, episode_idx=0)
    r2 = eng.run_episode(ctrl, seed=42, episode_idx=0)
    assert r1.total_decision_loss == r2.total_decision_loss
    assert r1.total_intervention_cost == r2.total_intervention_cost
    assert r1.total_intervention_cost <= float(cfg["max_budget_per_episode"]) + 1e-9


def test_allow_has_zero_cost_when_cost_weight_is_high() -> None:
    tr = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=7001, num_episodes=8, split_name="tr")
    va = generate_scenario_split_df(V3_SCENARIO_CONFIGS["in_distribution"], seed=9001, num_episodes=4, split_name="va")
    est = V3C2CausalEstimator("interaction_ridge")
    est.fit(tr, va)
    det = StructuralOODDetector()
    det.fit(tr)
    ctrl = DynamicCausalController(
        causal_estimator=est,
        ood_detector=det,
        intervention_costs={"allow": 0.0, "block": 0.15, "verify": 0.30, "reroute": 0.22},
        lambda_cost=100.0,  # Forces allow when cost dominates predicted delta
    )
    obs = AgentObservation("m", "c", "researcher_a", "analyst", "family_0", "p", 1, VerificationStatus.UNVERIFIED)
    dec = ctrl.select_action(obs, available_budget=1.8, rng=None)
    assert dec.action == InterventionAction.ALLOW
    assert dec.estimated_cost == 0.0
