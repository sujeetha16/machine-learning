"""Comprehensive V3-B test suite covering all 14 dynamic-environment requirements."""

from __future__ import annotations

import copy
import math
from dataclasses import fields

import numpy as np

from controller.baselines import IndependentVerificationController, NoInterventionController
from simulator.agent import AgentProfile
from simulator.dynamic_config import (
    DynamicReliabilitySchedule,
    DynamicSourceConfig,
    DynamicTopologyConfig,
    parse_dynamic_scenario_config,
)
from simulator.graph_generator import (
    apply_dynamic_topology_rules,
    build_base_graph,
    validate_graph_structure,
)
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation
from utils.config import load_config


def test_01_v2_compatibility_when_dynamic_disabled() -> None:
    cfg_v2 = load_config("configs/baselines.yaml")
    cfg_v3_off = copy.deepcopy(cfg_v2)
    cfg_v3_off["dynamic_scenario"] = {"enabled": False}

    e1 = PropagationEngine(cfg_v2)
    e2 = PropagationEngine(cfg_v3_off)
    r1 = e1.run_episode(NoInterventionController(), seed=101, episode_idx=0)
    r2 = e2.run_episode(NoInterventionController(), seed=101, episode_idx=0)

    assert r1.harmful_action_rate == r2.harmful_action_rate
    assert r1.task_accuracy == r2.task_accuracy
    assert r1.omission_rate == r2.omission_rate
    assert r1.num_messages == r2.num_messages
    assert r1.total_intervention_cost == r2.total_intervention_cost


def test_02_gradual_reliability_drift() -> None:
    agent = AgentProfile("researcher_a", "retrieval", base_error_prob=0.10, reliability_drift_per_step=0.05)
    assert math.isclose(agent.error_prob_at_step(0), 0.10, abs_tol=1e-12)
    assert math.isclose(agent.error_prob_at_step(4), 0.30, abs_tol=1e-12)
    assert agent.error_prob_at_step(5) > agent.error_prob_at_step(1)


def test_03_sudden_reliability_shift() -> None:
    sched = DynamicReliabilitySchedule(
        shift_step=3,
        shift_delta=0.35,
        shift_target_agents=("researcher_a",),
    )
    assert sched.shift_delta_for("researcher_a", 2) == 0.0
    assert sched.shift_delta_for("researcher_a", 3) == 0.35
    assert sched.shift_delta_for("researcher_b", 3) == 0.0


def test_04_verification_recovery_reduces_error_rate() -> None:
    agent = AgentProfile("researcher_a", "retrieval", base_error_prob=0.40)
    p_before = agent.error_prob_at_step(2, recovery_multiplier=1.0)
    p_after = agent.error_prob_at_step(2, recovery_multiplier=0.5)
    assert p_after < p_before
    assert math.isclose(p_after, 0.20, abs_tol=1e-12)


def test_05_dynamic_source_dependence_interpolates() -> None:
    src_cfg = DynamicSourceConfig(shared_source_prob_start=0.15, shared_source_prob_end=0.90)
    p0 = src_cfg.shared_source_prob_at_step(0, num_steps=10)
    pm = src_cfg.shared_source_prob_at_step(4, num_steps=10)
    p9 = src_cfg.shared_source_prob_at_step(9, num_steps=10)
    assert math.isclose(p0, 0.15, abs_tol=1e-12)
    assert p0 < pm < p9
    assert math.isclose(p9, 0.90, abs_tol=1e-12)


def test_06_source_family_reliability_shift() -> None:
    src_cfg = DynamicSourceConfig(
        source_shift_step=2,
        source_shift_overrides={"family_0": 0.48, "family_1": 0.10},
    )
    assert math.isclose(src_cfg.source_error_prob_at_step("family_0", 0.08, 1), 0.08, abs_tol=1e-12)
    assert math.isclose(src_cfg.source_error_prob_at_step("family_0", 0.08, 2), 0.48, abs_tol=1e-12)
    assert math.isclose(src_cfg.source_error_prob_at_step("family_2", 0.12, 2), 0.12, abs_tol=1e-12)


def test_07_agent_outage_removes_incident_edges() -> None:
    g = build_base_graph()
    topo = DynamicTopologyConfig(outage_agent="researcher_b", outage_steps=(3, 4))
    g_out = apply_dynamic_topology_rules(g, step=3, topo_cfg=topo)
    assert g_out.in_degree("researcher_b") == 0
    assert g_out.out_degree("researcher_b") == 0
    g_ok = apply_dynamic_topology_rules(g, step=5, topo_cfg=topo)
    assert g_ok.out_degree("researcher_b") > 0


def test_08_edge_addition_and_removal() -> None:
    g = build_base_graph()
    topo = DynamicTopologyConfig(
        extra_edges_at_step={1: (("researcher_a", "executor"),)},
        remove_edges_at_step={1: (("researcher_b", "verifier"),)},
    )
    g1 = apply_dynamic_topology_rules(g, step=1, topo_cfg=topo)
    assert g1.has_edge("researcher_a", "executor")
    assert not g1.has_edge("researcher_b", "verifier")


def test_09_dynamic_edge_costs_and_corruption() -> None:
    topo = DynamicTopologyConfig(
        edge_corruption_probs={("researcher_a", "executor"): 0.25},
        edge_cost_multipliers={("verifier", "executor"): 1.5},
        step_cost_multiplier_per_step=0.10,
    )
    assert math.isclose(topo.corruption_prob_for("researcher_a", "executor"), 0.25, abs_tol=1e-12)
    assert topo.corruption_prob_for("researcher_a", "analyst") == 0.0
    assert math.isclose(topo.cost_multiplier_for("verifier", "executor", 2), 1.5 * 1.2, abs_tol=1e-12)

    cfg = load_config("configs/v3/topology_shift.yaml")
    eng = PropagationEngine(cfg)
    res = eng.run_episode(IndependentVerificationController(), seed=42, episode_idx=0)
    # Dynamic cost multiplier must raise total cost above static base cost of 0.30 * num_verifications
    assert res.num_verifications > 0
    assert res.total_intervention_cost > 0.30 * res.num_verifications


def test_10_probability_bounds_enforced() -> None:
    agent = AgentProfile("researcher_a", "retrieval", base_error_prob=0.90, reliability_drift_per_step=0.20)
    assert 0.01 <= agent.error_prob_at_step(10, shift_delta=0.5) <= 0.95
    assert 0.01 <= agent.error_prob_at_step(0, shift_delta=-5.0, recovery_multiplier=0.1) <= 0.95


def test_11_reproducibility_with_identical_seeds() -> None:
    cfg = load_config("configs/v3/combined_shift.yaml")
    eng = PropagationEngine(cfg)
    r1 = eng.run_episode(NoInterventionController(), seed=2026, episode_idx=3)
    r2 = eng.run_episode(NoInterventionController(), seed=2026, episode_idx=3)
    assert r1.harmful_action_rate == r2.harmful_action_rate
    assert r1.task_accuracy == r2.task_accuracy
    assert r1.num_messages == r2.num_messages
    assert [m.is_correct for m in r1.step_logs] == [m.is_correct for m in r2.step_logs]


def test_12_different_scenarios_produce_different_outcomes() -> None:
    cfg_in = load_config("configs/v3/in_distribution.yaml")
    cfg_shift = load_config("configs/v3/agent_reliability_shift.yaml")
    eng_in = PropagationEngine(cfg_in)
    eng_shift = PropagationEngine(cfg_shift)

    harm_in = float(np.mean([eng_in.run_episode(NoInterventionController(), seed=77, episode_idx=i).harmful_action_rate for i in range(40)]))
    harm_shift = float(np.mean([eng_shift.run_episode(NoInterventionController(), seed=77, episode_idx=i).harmful_action_rate for i in range(40)]))
    assert harm_shift > harm_in + 0.02


def test_13_anti_leakage_excludes_hidden_dynamic_state() -> None:
    forbidden = {
        "is_correct",
        "error_origin",
        "ground_truth",
        "agent_recovery_mult",
        "claim_source_correctness",
        "shift_delta",
    }
    obs_fields = {f.name for f in fields(AgentObservation)}
    assert obs_fields.isdisjoint(forbidden)


def test_14_valid_graph_structure_across_all_v3_configs() -> None:
    paths = [
        "configs/v3/in_distribution.yaml",
        "configs/v3/source_reliability_shift.yaml",
        "configs/v3/shared_source_dependence_shift.yaml",
        "configs/v3/topology_shift.yaml",
        "configs/v3/agent_reliability_shift.yaml",
        "configs/v3/combined_shift.yaml",
    ]
    for p in paths:
        cfg = load_config(p)
        d_cfg = parse_dynamic_scenario_config(cfg)
        g_base = build_base_graph()
        for step in range(int(cfg["num_steps"])):
            g_t = apply_dynamic_topology_rules(g_base, step, d_cfg.topology)
            assert validate_graph_structure(g_t), f"Invalid graph in {p} at step {step}"
