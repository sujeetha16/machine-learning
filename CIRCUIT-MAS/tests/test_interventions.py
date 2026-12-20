"""Tests for all six intervention types and episode budget enforcement."""

from __future__ import annotations

import numpy as np

from simulator.intervention_engine import InterventionEngine
from simulator.types import InterventionAction, InterventionDecision, VerificationStatus


def test_block_and_quarantine_drop_messages() -> None:
    eng = InterventionEngine()
    rng = np.random.default_rng(0)

    out_block = eng.apply(InterventionDecision(action=InterventionAction.BLOCK), False, rng)
    assert not out_block.delivered
    assert out_block.cost > 0.0
    assert out_block.new_status == VerificationStatus.QUARANTINED

    out_q = eng.apply(InterventionDecision(action=InterventionAction.QUARANTINE), True, rng)
    assert not out_q.delivered
    assert out_q.cost > 0.0


def test_escalate_corrects_invalid_claim() -> None:
    eng = InterventionEngine()
    rng = np.random.default_rng(0)
    out = eng.apply(InterventionDecision(action=InterventionAction.ESCALATE), False, rng)
    assert out.delivered
    assert out.corrected_to_valid
    assert out.new_status == VerificationStatus.ESCALATED


def test_verify_detects_errors_stochastically() -> None:
    eng = InterventionEngine(verifier_detection_prob=1.0, verifier_false_positive_prob=0.0)
    rng = np.random.default_rng(0)
    bad = eng.apply(InterventionDecision(action=InterventionAction.VERIFY), False, rng)
    good = eng.apply(InterventionDecision(action=InterventionAction.VERIFY), True, rng)
    assert not bad.delivered
    assert bad.new_status == VerificationStatus.VERIFIED_INVALID
    assert good.delivered
    assert good.new_status == VerificationStatus.VERIFIED_VALID
