"""Anti-leakage test ensuring ground-truth labels are never exposed to controllers."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from controller.base import BaseController
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation, InterventionAction, InterventionDecision
from utils.config import load_config

FORBIDDEN_FIELDS = {"is_correct", "error_origin", "ground_truth", "claim_source_correctness"}


class SpyController(BaseController):
    name = "spy"

    def __init__(self) -> None:
        self.observed_count = 0

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        assert isinstance(observation, AgentObservation)
        for bad in FORBIDDEN_FIELDS:
            assert not hasattr(observation, bad), f"Leakage detected: {bad}"
        self.observed_count += 1
        return InterventionDecision(action=InterventionAction.ALLOW)


def test_agent_observation_schema_has_no_ground_truth() -> None:
    names = {f.name for f in fields(AgentObservation)}
    assert names.isdisjoint(FORBIDDEN_FIELDS)


def test_controller_never_receives_ground_truth() -> None:
    cfg = load_config("configs/default_sim.yaml")
    engine = PropagationEngine(cfg)
    spy = SpyController()
    res = engine.run_episode(spy, seed=7, episode_idx=0)
    assert spy.observed_count == res.num_messages
    assert spy.observed_count > 0
