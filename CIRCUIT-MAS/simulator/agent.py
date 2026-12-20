"""Agent definitions and dynamic reliability helpers."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_AGENTS: tuple[str, ...] = (
    "planner",
    "researcher_a",
    "researcher_b",
    "analyst",
    "verifier",
    "executor",
)


@dataclass(frozen=True)
class AgentProfile:
    """Static and drift configuration for a single agent node."""

    agent_id: str
    role: str
    base_error_prob: float
    reliability_drift_per_step: float = 0.0

    def error_prob_at_step(
        self,
        step: int,
        shift_delta: float = 0.0,
        recovery_multiplier: float = 1.0,
    ) -> float:
        """Compute bounded error probability at simulation step `step`."""
        val = (self.base_error_prob + self.reliability_drift_per_step * step + shift_delta) * recovery_multiplier
        return float(min(0.95, max(0.01, val)))


def build_default_agents(
    agent_error_probs: dict[str, float],
    drift_per_step: float = 0.0,
    agent_specific_drift: dict[str, float] | None = None,
) -> dict[str, AgentProfile]:
    """Build the six canonical CIRCUIT-MAS agents from config probabilities."""
    roles = {
        "planner": "Task decomposition & claim routing",
        "researcher_a": "Primary evidence retrieval",
        "researcher_b": "Secondary evidence retrieval",
        "analyst": "Claim synthesis & reasoning",
        "verifier": "Evidence checking & consensus assessment",
        "executor": "Final decision execution",
    }
    agents: dict[str, AgentProfile] = {}
    for agent_id in DEFAULT_AGENTS:
        prob = float(agent_error_probs.get(agent_id, 0.10))
        drift = float(
            agent_specific_drift[agent_id]
            if agent_specific_drift and agent_id in agent_specific_drift
            else drift_per_step
        )
        agents[agent_id] = AgentProfile(
            agent_id=agent_id,
            role=roles[agent_id],
            base_error_prob=prob,
            reliability_drift_per_step=drift,
        )
    return agents
