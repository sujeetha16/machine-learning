"""Provider-independent agent identity, capability control, HMAC integrity, and replay protection."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
from typing import Dict, FrozenSet, Set

from .errors import CapabilityError, IdentityError, ReplayError, ValidationError
from .models import AgentCapability, MessageEnvelope


@dataclass(frozen=True)
class AgentIdentity:
    """Registered agent identity (authentication proves sender identity, NOT reasoning truthfulness)."""

    agent_id: str
    provider: str
    capabilities: FrozenSet[AgentCapability]
    shared_secret: str
    active: bool = True


class AgentRegistry:
    """Tracks registered agents, capabilities, HMAC signatures, and replay state."""

    def __init__(self) -> None:
        self._agents: Dict[str, AgentIdentity] = {}
        self._last_seq: Dict[str, int] = {}
        self._seen_message_ids: Set[str] = set()
        self._seen_nonces: Set[str] = set()

    def register_agent(
        self,
        agent_id: str,
        provider: str,
        capabilities: FrozenSet[AgentCapability],
        shared_secret: str,
    ) -> AgentIdentity:
        if not agent_id.strip() or not provider.strip() or not shared_secret:
            raise ValidationError("agent_id, provider, and shared_secret must be non-empty.")
        if agent_id in self._agents:
            raise IdentityError(f"Duplicate agent_id '{agent_id}' cannot be re-registered.")
        ident = AgentIdentity(
            agent_id=agent_id,
            provider=provider,
            capabilities=frozenset(capabilities),
            shared_secret=shared_secret,
        )
        self._agents[agent_id] = ident
        self._last_seq[agent_id] = 0
        return ident

    def get_agent(self, agent_id: str) -> AgentIdentity:
        if agent_id not in self._agents:
            raise IdentityError(f"Unknown agent_id '{agent_id}'.")
        ident = self._agents[agent_id]
        if not ident.active:
            raise IdentityError(f"Agent '{agent_id}' is deactivated.")
        return ident

    def require_capability(self, agent_id: str, capability: AgentCapability) -> None:
        ident = self.get_agent(agent_id)
        if capability not in ident.capabilities:
            raise CapabilityError(f"Agent '{agent_id}' lacks required capability '{capability.value}'.")

    def sign_envelope(self, envelope: MessageEnvelope) -> MessageEnvelope:
        ident = self.get_agent(envelope.sender_id)
        sig = hmac.new(
            ident.shared_secret.encode("utf-8"),
            envelope.canonical_payload().encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return MessageEnvelope(
            message_id=envelope.message_id,
            sender_id=envelope.sender_id,
            recipient_id=envelope.recipient_id,
            sequence_num=envelope.sequence_num,
            nonce=envelope.nonce,
            claims=envelope.claims,
            evidence=envelope.evidence,
            edges=envelope.edges,
            hmac_signature=sig,
        )

    def verify_and_record_message(self, envelope: MessageEnvelope) -> AgentIdentity:
        """Verify sender identity, HMAC integrity, and replay/sequence invariants."""
        if not envelope.message_id.strip() or not envelope.nonce.strip() or envelope.sequence_num <= 0:
            raise ValidationError("message_id, nonce must be non-empty and sequence_num must be > 0.")
        ident = self.get_agent(envelope.sender_id)
        expected_sig = hmac.new(
            ident.shared_secret.encode("utf-8"),
            envelope.canonical_payload().encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not envelope.hmac_signature or not hmac.compare_digest(envelope.hmac_signature, expected_sig):
            raise IdentityError(f"Invalid HMAC signature for sender '{envelope.sender_id}' (impersonation or tampering).")
        if envelope.message_id in self._seen_message_ids:
            raise ReplayError(f"Duplicate message_id '{envelope.message_id}'.")
        if envelope.nonce in self._seen_nonces:
            raise ReplayError(f"Replayed nonce '{envelope.nonce}'.")
        if envelope.sequence_num <= self._last_seq[envelope.sender_id]:
            raise ReplayError(
                f"Non-monotonic sequence_num {envelope.sequence_num} <= {self._last_seq[envelope.sender_id]} "
                f"for '{envelope.sender_id}'."
            )
        self._seen_message_ids.add(envelope.message_id)
        self._seen_nonces.add(envelope.nonce)
        self._last_seq[envelope.sender_id] = envelope.sequence_num
        return ident
