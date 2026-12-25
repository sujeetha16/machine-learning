"""Provider-agnostic agent adapter interfaces and opt-in real-provider contracts (CPATV v0.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Tuple

from ..models import ClaimRecord, EvidenceRecord


@dataclass(frozen=True)
class AgentTurnRequest:
    """Structured prompt/context sent to a provider adapter."""

    agent_id: str
    task_id: str
    prompt: str
    context: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentTurnResponse:
    """Structured response returned by a provider adapter."""

    agent_id: str
    raw_text: str
    claims: Tuple[ClaimRecord, ...]
    evidence: Tuple[EvidenceRecord, ...]
    provider_name: str
    model_id: str


class ProviderAdapter(ABC):
    """Abstract interface shared by local mock adapters and opt-in external provider adapters."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return canonical provider name."""

    @abstractmethod
    def generate_turn(self, request: AgentTurnRequest) -> AgentTurnResponse:
        """Execute one structured agent turn without calling external APIs unless opt-in enabled."""


class OptInExternalProviderStub(ProviderAdapter):
    """Base contract for opt-in external SDK adapters (OpenAI, Anthropic, Google) — never called silently."""

    def __init__(self, provider: str, model_id: str, opt_in_enabled: bool = False) -> None:
        self._provider = provider
        self._model_id = model_id
        self._opt_in_enabled = opt_in_enabled

    @property
    def provider_name(self) -> str:
        return self._provider

    def generate_turn(self, request: AgentTurnRequest) -> AgentTurnResponse:
        if not self._opt_in_enabled:
            raise NotImplementedError(
                f"External provider '{self._provider}' is disabled (opt_in_enabled=False). "
                "Use MockAgentAdapter for deterministic local execution."
            )
        raise NotImplementedError(
            f"Opt-in external SDK transport for '{self._provider}' ({self._model_id}) is scheduled for Sprint 2."
        )
