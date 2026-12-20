"""Tests verifying folded GraphRiskModel matches sklearn reference within 1e-12."""

from __future__ import annotations

from controller.baselines import NoInterventionController
from models.graph_model import GraphRiskModel
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation, VerificationStatus
from utils.config import load_config


def test_graph_model_folded_matches_sklearn_within_1e12() -> None:
    cfg = load_config("configs/baselines.yaml")
    engine = PropagationEngine(cfg)
    base = NoInterventionController()
    train_logs = []
    for i in range(40):
        train_logs.extend(engine.run_episode(base, seed=7001, episode_idx=i).step_logs)

    source_vocab = tuple(sorted(cfg["source_family_error_probs"].keys()))
    for use_prov in (True, False):
        for use_graph in (True, False):
            gm = GraphRiskModel(
                source_vocab=source_vocab,
                use_provenance=use_prov,
                use_graph_features=use_graph,
            )
            gm.fit_from_logs(train_logs)
            for row in train_logs[:200]:
                obs = AgentObservation(
                    message_id=row.message_id,
                    claim_id=row.claim_id,
                    sender_id=row.sender_id,
                    receiver_id=row.receiver_id,
                    source_id=row.source_id,
                    parent_message_id=row.parent_message_id,
                    step=row.step,
                    verification_status=VerificationStatus.UNVERIFIED,
                    ancestry_depth=row.ancestry_depth,
                    shared_source_agent_count=row.shared_source_agent_count,
                    same_claim_agreeing_messages=row.same_claim_agreeing_messages,
                    distinct_sources_for_claim=row.distinct_sources_for_claim,
                    path_risk_degree=row.path_risk_degree,
                )
                p_fast = gm.predict_error_prob(obs)
                p_ref = gm.predict_error_prob_sklearn(obs)
                assert abs(p_fast - p_ref) < 1e-12
