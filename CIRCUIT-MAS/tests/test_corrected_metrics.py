"""Unit tests verifying every corrected metric definition and denominator."""

from __future__ import annotations

import math

from controller.baselines import (
    IndependentVerificationController,
    NoInterventionController,
    TargetedEdgeBlockController,
)
from experiments.evaluate import summarize_episodes
from simulator.propagation_engine import PropagationEngine
from simulator.types import (
    AgentObservation,
    EpisodeResult,
    InterventionAction,
    InterventionDecision,
    VerificationStatus,
)
from utils.config import load_config


class _BlockAllController:
    name = "block_all"

    def reset_episode(self, episode_idx: int) -> None:
        pass

    def select_action(self, observation: AgentObservation, available_budget: float, rng) -> InterventionDecision:
        return InterventionDecision(action=InterventionAction.BLOCK)


def test_partition_harmful_accuracy_omission_sums_to_one() -> None:
    cfg = load_config("configs/default_sim.yaml")
    cfg["max_budget_per_episode"] = 100.0
    engine = PropagationEngine(cfg)

    for ctrl in (NoInterventionController(), _BlockAllController(), IndependentVerificationController()):
        res = engine.run_episode(ctrl, seed=55, episode_idx=0)
        total = res.harmful_action_rate + res.task_accuracy + res.omission_rate
        assert math.isclose(total, 1.0, abs_tol=1e-12)


def test_block_all_yields_full_omission_and_no_propagation() -> None:
    cfg = load_config("configs/default_sim.yaml")
    cfg["max_budget_per_episode"] = 100.0
    cfg["omission_cost_weight"] = 0.75
    engine = PropagationEngine(cfg)

    res = engine.run_episode(_BlockAllController(), seed=55, episode_idx=0)
    assert math.isclose(res.omission_rate, 1.0, abs_tol=1e-12)
    assert math.isclose(res.harmful_action_rate, 0.0, abs_tol=1e-12)
    assert math.isclose(res.task_accuracy, 0.0, abs_tol=1e-12)
    assert math.isclose(res.error_propagation_rate, 0.0, abs_tol=1e-12)
    assert math.isclose(res.total_decision_loss, 0.75, abs_tol=1e-12)
    assert res.num_blocks == res.num_interventions


def test_message_and_claim_recall_are_bounded_in_zero_one() -> None:
    cfg = load_config("configs/default_sim.yaml")
    cfg["max_budget_per_episode"] = 100.0
    engine = PropagationEngine(cfg)
    results = [engine.run_episode(_BlockAllController(), seed=10, episode_idx=i) for i in range(10)]
    s = summarize_episodes(results)
    assert 0.0 <= s["intervention_recall_message"] <= 1.0
    assert 0.0 <= s["intervention_recall_claim"] <= 1.0
    assert 0.0 <= s["intervention_precision"] <= 1.0
    assert math.isclose(s["intervention_recall_message"], 1.0, abs_tol=1e-12)


def test_false_block_and_false_verification_are_separated() -> None:
    cfg = load_config("configs/default_sim.yaml")
    cfg["max_budget_per_episode"] = 100.0
    engine = PropagationEngine(cfg)

    r_block = engine.run_episode(TargetedEdgeBlockController(("researcher_a", "analyst")), seed=12, episode_idx=0)
    assert r_block.num_blocks > 0
    assert r_block.num_verifications == 0
    assert r_block.false_verification_rate == 0.0
    assert r_block.false_verify_drop_rate == 0.0

    r_ver = engine.run_episode(IndependentVerificationController(), seed=12, episode_idx=0)
    assert r_ver.num_verifications > 0
    assert r_ver.num_blocks == 0
    assert r_ver.false_block_rate == 0.0
    assert 0.0 <= r_ver.false_verify_drop_rate <= r_ver.false_verification_rate + 1e-12


def test_total_decision_loss_matches_weighted_sum() -> None:
    ep = EpisodeResult(
        episode_idx=0,
        seed=0,
        num_claims=4,
        claim_outcomes={"a": True, "b": False, "c": False, "d": True},
        claim_harmful={"a": False, "b": True, "c": False, "d": False},
        claim_reached_executor={"a": True, "b": True, "c": False, "d": True},
        claim_incorrect_reached_executor={"a": False, "b": True, "c": False, "d": False},
        claim_omitted={"a": False, "b": False, "c": True, "d": False},
        omission_cost_weight=0.6,
    )
    assert math.isclose(ep.harmful_action_rate, 0.25, abs_tol=1e-12)
    assert math.isclose(ep.omission_rate, 0.25, abs_tol=1e-12)
    assert math.isclose(ep.task_accuracy, 0.50, abs_tol=1e-12)
    assert math.isclose(ep.total_decision_loss, 0.25 + 0.6 * 0.25, abs_tol=1e-12)
