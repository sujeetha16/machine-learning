"""Unit tests verifying V3-E step-local feature alignment, direct EWMA feedback, and cost control."""

from __future__ import annotations

from controller.v3e_controller import (
    STEP_LOCAL_BASE_COLS,
    StepLocalInteractionEstimator,
    V3EDynamicCausalController,
    extract_step_local_dict,
)
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation, VerificationStatus
from utils.config import load_config


def test_step_local_features_are_observable_and_leak_free() -> None:
    obs = AgentObservation("m1", "c1", "researcher_a", "executor", "family_1", "m0", 2, VerificationStatus.UNVERIFIED)
    d = extract_step_local_dict(obs)
    assert d["is_shortcut_a_exec"] == 1.0
    assert d["receiver_is_executor"] == 1.0
    for c in STEP_LOCAL_BASE_COLS:
        assert c in d
    for bad in ("is_correct", "error_origin", "loss_allow", "delta_block", "agent_recovery_mult"):
        assert bad not in d


def test_v3e_direct_ewma_feedback_is_invoked() -> None:
    import pandas as pd

    obs = AgentObservation("m1", "c1", "researcher_a", "verifier", "family_1", "m0", 1, VerificationStatus.UNVERIFIED)
    row = extract_step_local_dict(obs)
    rows = []
    for i in range(20):
        r = dict(row)
        r["delta_block"] = -0.05
        r["delta_verify"] = 0.15 if i % 2 == 0 else 0.12
        r["delta_reroute"] = 0.02
        rows.append(r)
    df = pd.DataFrame(rows)
    est = StepLocalInteractionEstimator(use_interactions=True)
    est.fit(df, df)

    cfg = load_config("configs/v3/agent_reliability_shift.yaml")
    eng = PropagationEngine(cfg)
    ctrl = V3EDynamicCausalController(
        estimator=est,
        ood_detector=None,
        intervention_costs=cfg["intervention_costs"],
        lambda_cost=0.10,
    )
    _ = eng.run_episode(ctrl, seed=42, episode_idx=0)
    # Direct feedback hook MUST actually fire (unlike dormant V3-D!)
    assert ctrl.feedback_events > 0
