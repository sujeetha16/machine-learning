"""Paired RNG stream management for reproducible counterfactual simulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpisodeRNGStreams:
    """Independent RNG streams for one episode so counterfactual forks stay aligned."""

    sources: np.random.Generator
    errors: np.random.Generator
    topology: np.random.Generator
    interventions: np.random.Generator
    controller: np.random.Generator


def make_episode_rng_streams(base_seed: int, episode_idx: int) -> EpisodeRNGStreams:
    """Derive independent, deterministic RNG streams for an episode.

    Using distinct SeedSequence spawns prevents an extra random draw in one
    subsystem (e.g., an intervention calling the verifier) from shifting the
    exogenous source or error draws in a paired counterfactual comparison.
    """
    ss = np.random.SeedSequence([int(base_seed), int(episode_idx)])
    s_src, s_err, s_topo, s_int, s_ctrl = ss.spawn(5)
    return EpisodeRNGStreams(
        sources=np.random.default_rng(s_src),
        errors=np.random.default_rng(s_err),
        topology=np.random.default_rng(s_topo),
        interventions=np.random.default_rng(s_int),
        controller=np.random.default_rng(s_ctrl),
    )
