"""Deterministic local mock agent adapter for CPATV v0.1 end-to-end demonstrations."""

from __future__ import annotations

from typing import Dict

from .base import AgentTurnRequest, AgentTurnResponse, ProviderAdapter


class MockAgentAdapter(ProviderAdapter):
    """Deterministic in-memory mock adapter requiring zero API keys or network calls."""

    def __init__(self, scripted_responses: Dict[str, AgentTurnResponse] | None = None) -> None:
        self._scripted = dict(scripted_responses or {})

    @property
    def provider_name(self) -> str:
        return "mock_local"

    def register_response(self, agent_id: str, response: AgentTurnResponse) -> None:
        self._scripted[agent_id] = response

    def generate_turn(self, request: AgentTurnRequest) -> AgentTurnResponse:
        if request.agent_id in self._scripted:
            return self._scripted[request.agent_id]
        return AgentTurnResponse(
            agent_id=request.agent_id,
            raw_text=f"Mock response for {request.task_id}",
            claims=(),
            evidence=(),
            provider_name=self.provider_name,
            model_id="mock-deterministic-v0",
        )
