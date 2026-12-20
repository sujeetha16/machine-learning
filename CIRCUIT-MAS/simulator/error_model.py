"""Error generation supporting independent, shared-source, cascading, and adversarial errors."""

from __future__ import annotations

import numpy as np

from simulator.agent import AgentProfile
from simulator.source_generator import SourceState


class ErrorModel:
    """Stochastic error generator driving hidden ground-truth correctness labels."""

    def __init__(
        self,
        shared_source_strength: float = 0.65,
        cascade_copy_prob: float = 0.75,
        adversarial_injection_prob: float = 0.0,
    ) -> None:
        self.shared_source_strength = float(shared_source_strength)
        self.cascade_copy_prob = float(cascade_copy_prob)
        self.adversarial_injection_prob = float(adversarial_injection_prob)

    def sample_initial_claim(
        self,
        agent: AgentProfile,
        claim_id: str,
        source_id: str,
        source_state: SourceState,
        step: int,
        rng: np.random.Generator,
        force_incorrect: bool = False,
    ) -> tuple[bool, str]:
        """Sample (is_correct, error_origin) for a newly retrieved claim."""
        if force_incorrect:
            return False, "injected"

        # Adversarial corruption overrides normal source/agent draws
        if self.adversarial_injection_prob > 0.0 and rng.random() < self.adversarial_injection_prob:
            return False, "adversarial"

        source_ok = source_state.claim_source_correctness[claim_id][source_id]
        agent_err = rng.random() < agent.error_prob_at_step(step)

        # Shared-source mixture induces correlated errors across agents citing `source_id`
        if rng.random() < self.shared_source_strength:
            if not source_ok:
                return False, "source"
            if agent_err:
                return False, "agent"
            return True, "none"

        # Independent agent error draw
        if agent_err:
            return False, "agent"
        return True, "none"

    def propagate_message(
        self,
        sender_is_correct: bool,
        receiver: AgentProfile,
        step: int,
        rng: np.random.Generator,
        sender_error_origin: str = "none",
    ) -> tuple[bool, str]:
        """Propagate correctness state across an agent transition."""
        if self.adversarial_injection_prob > 0.0 and rng.random() < self.adversarial_injection_prob:
            return False, "adversarial"

        # Cascading error inheritance: downstream agent assumes upstream claim is reliable
        if rng.random() < self.cascade_copy_prob:
            if not sender_is_correct:
                origin = sender_error_origin if sender_error_origin != "none" else "cascade"
                return False, origin
            # Even when copying a valid claim, a receiver can occasionally introduce a new error
            if rng.random() < receiver.error_prob_at_step(step) * 0.35:
                return False, "agent"
            return True, "none"

        # Independent re-evaluation by receiver
        if rng.random() < receiver.error_prob_at_step(step):
            return False, "agent"
        return True, "none"
