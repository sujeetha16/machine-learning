"""Tests for provenance lineage tracking and shared-source metadata."""

from __future__ import annotations

from controller.baselines import NoInterventionController
from simulator.propagation_engine import PropagationEngine
from utils.config import load_config


def test_provenance_lineage_is_well_formed() -> None:
    cfg = load_config("configs/default_sim.yaml")
    engine = PropagationEngine(cfg)
    result = engine.run_episode(NoInterventionController(), seed=123, episode_idx=0)

    assert result.num_messages > 0
    seen_ids = set()
    for log in result.step_logs:
        assert log.message_id not in seen_ids
        seen_ids.add(log.message_id)
        assert log.source_id in cfg["source_family_error_probs"]
        assert log.ancestry_depth >= 1
        assert log.parent_message_id is not None
        assert log.shared_source_agent_count >= 1
