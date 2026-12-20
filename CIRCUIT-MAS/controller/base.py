"""Base controller interface strictly restricted to AgentObservation inputs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from simulator.types import AgentObservation, InterventionDecision


class BaseController(ABC):
    """Abstract base class for all CIRCUIT-MAS communication controllers."""

    name: str = "base"

    def reset_episode(self, episode_idx: int) -> None:
        """Optional hook called at the start of each episode."""
        _ = episode_idx

    @abstractmethod
    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        """Choose an intervention using ONLY observable message metadata."""
