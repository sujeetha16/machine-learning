"""Evidence source-family generator inducing realistic shared-source error correlation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SourceState:
    """Hidden state of evidence-source families for a single episode."""

    family_ids: tuple[str, ...]
    family_error_probs: dict[str, float]
    # claim_id -> {source_id -> True if source yields correct evidence for that claim}
    claim_source_correctness: dict[str, dict[str, bool]]


class SourceFamilyGenerator:
    """Generates source-family identities and episode-level source correctness realizations."""

    def __init__(self, source_family_error_probs: dict[str, float]) -> None:
        if not source_family_error_probs:
            raise ValueError("At least one source family must be configured.")
        self.family_ids = tuple(sorted(source_family_error_probs.keys()))
        self.family_error_probs = {
            k: float(v) for k, v in source_family_error_probs.items()
        }

    def sample_episode_sources(
        self,
        claim_ids: list[str],
        rng: np.random.Generator,
        effective_error_probs: dict[str, float] | None = None,
    ) -> SourceState:
        """Sample hidden correctness for each (claim, source_family) pair."""
        probs = effective_error_probs if effective_error_probs is not None else self.family_error_probs
        claim_map: dict[str, dict[str, bool]] = {}
        for cid in claim_ids:
            claim_map[cid] = {}
            for fid in self.family_ids:
                err_p = float(min(0.95, max(0.01, probs.get(fid, self.family_error_probs[fid]))))
                claim_map[cid][fid] = bool(rng.random() >= err_p)
        return SourceState(
            family_ids=self.family_ids,
            family_error_probs={k: float(probs.get(k, self.family_error_probs[k])) for k in self.family_ids},
            claim_source_correctness=claim_map,
        )

    def assign_source(self, rng: np.random.Generator, prefer_family: str | None = None) -> str:
        """Assign an evidence source family ID to an originating research message."""
        if prefer_family is not None and prefer_family in self.family_ids:
            return prefer_family
        idx = int(rng.integers(0, len(self.family_ids)))
        return self.family_ids[idx]
