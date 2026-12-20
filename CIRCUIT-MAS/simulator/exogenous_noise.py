"""Semantic-keyed Common-Random-Number (CRN) exogenous randomness engine for V3-C.

Every stochastic event in the simulator is mapped deterministically to a uniform
random variable U in [0, 1) via a cryptographic hash (BLAKE2b-64) of:
    (base_seed, episode_idx, event_type, semantic_identifiers...)

Why this guarantees true counterfactual alignment:
1. ZERO sequential consumption: blocking or dropping message A cannot shift the
   random draw assigned to message B.
2. Exact independence: distinct event_types or semantic keys produce independent
   pseudo-random uniforms.
3. Exact alignment: evaluating the same edge under allow/block/verify/reroute
   reuses the exact same exogenous draws for all shared upstream and downstream
   events.
4. Immutable and stateless: no mutable RNG cursor is shared across branches.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

_TWO_TO_64 = float(1 << 64)


def _hash_uniform(parts: tuple[object, ...]) -> float:
    """Map an arbitrary tuple of semantic keys deterministically to U in [0, 1)."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    val = int.from_bytes(digest, byteorder="big", signed=False)
    return float(val) / _TWO_TO_64


@dataclass(frozen=True)
class ExogenousNoiseTable:
    """Read-only, semantically indexed exogenous random variables for one episode."""

    base_seed: int
    episode_idx: int

    def source_correct(self, source_id: str, claim_id: str, regime_tag: str = "init") -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "source_ok", regime_tag, claim_id, source_id))

    def source_assign(self, claim_id: str, slot: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "source_assign", claim_id, slot))

    def source_share(self, claim_id: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "source_share", claim_id))

    def init_agent_error(self, claim_id: str, agent_id: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "init_agent_err", claim_id, agent_id))

    def init_shared_mix(self, claim_id: str, agent_id: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "init_shared_mix", claim_id, agent_id))

    def init_adversarial(self, claim_id: str, agent_id: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "init_adv", claim_id, agent_id))

    def prop_adversarial(self, step: int, claim_id: str, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "prop_adv", step, claim_id, sender, receiver))

    def prop_edge_corruption(self, step: int, claim_id: str, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "prop_corr", step, claim_id, sender, receiver))

    def prop_cascade_copy(self, step: int, claim_id: str, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "prop_copy", step, claim_id, sender, receiver))

    def prop_receiver_error(self, step: int, claim_id: str, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "prop_recv_err", step, claim_id, sender, receiver))

    def verify_outcome(self, step: int, claim_id: str, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "verify_out", step, claim_id, sender, receiver))

    def reroute_outcome(self, step: int, claim_id: str, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "reroute_out", step, claim_id, sender, receiver))

    def topology_edge_active(self, step: int, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "topo_edge", step, sender, receiver))

    def topology_edge_drop(self, step: int, sender: str, receiver: str) -> float:
        return _hash_uniform((self.base_seed, self.episode_idx, "topo_drop", step, sender, receiver))
