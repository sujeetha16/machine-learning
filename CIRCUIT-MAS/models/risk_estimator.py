"""Dependence-aware empirical risk estimator using observable provenance and influence stats."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from simulator.types import AgentObservation, StepLog


class DependenceAwareRiskEstimator:
    """Estimates P(message is incorrect | observable metadata) with Beta-smoothed priors.

    Supports ablation toggles:
    - `use_provenance`: incorporate source-family error rates.
    - `use_dependence`: penalize shared-source false consensus and long ancestry chains.
    """

    def __init__(
        self,
        use_provenance: bool = True,
        use_dependence: bool = True,
        prior_alpha: float = 2.0,
        prior_beta: float = 8.0,
    ) -> None:
        self.use_provenance = use_provenance
        self.use_dependence = use_dependence
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)

        self.agent_err: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [err, total]
        self.source_err: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        self.edge_err: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
        self.global_err: list[int] = [0, 0]

    def fit_from_logs(self, logs: Iterable[StepLog]) -> None:
        """Fit error probabilities from historical training-episode logs (strictly disjoint seeds)."""
        for row in logs:
            err = 0 if row.is_correct else 1
            self.global_err[0] += err
            self.global_err[1] += 1
            self.agent_err[row.sender_id][0] += err
            self.agent_err[row.sender_id][1] += 1
            self.source_err[row.source_id][0] += err
            self.source_err[row.source_id][1] += 1
            edge = (row.sender_id, row.receiver_id)
            self.edge_err[edge][0] += err
            self.edge_err[edge][1] += 1

    def _smoothed_rate(self, counts: list[int]) -> float:
        return (counts[0] + self.prior_alpha) / (counts[1] + self.prior_alpha + self.prior_beta)

    def predict_error_prob(self, obs: AgentObservation) -> float:
        """Predict P(message is incorrect) using strictly AgentObservation fields."""
        p_global = self._smoothed_rate(self.global_err)
        p_sender = self._smoothed_rate(self.agent_err[obs.sender_id])
        p_edge = self._smoothed_rate(self.edge_err[(obs.sender_id, obs.receiver_id)])

        if self.use_provenance:
            p_source = self._smoothed_rate(self.source_err[obs.source_id])
            risk = 0.25 * p_global + 0.25 * p_sender + 0.20 * p_edge + 0.30 * p_source
        else:
            risk = 0.35 * p_global + 0.35 * p_sender + 0.30 * p_edge

        if self.use_dependence:
            # Shared-source amplification: multiple agents citing the same source
            # should NOT reduce uncertainty as if they were independent evidence.
            shared_bonus = 0.04 * max(0, obs.shared_source_agent_count - 1)
            depth_bonus = 0.02 * max(0, obs.ancestry_depth - 1)
            # Genuine multi-source diversity slightly lowers estimated risk
            diversity_discount = 0.03 * max(0, obs.distinct_sources_for_claim - 1)
            risk = risk + shared_bonus + depth_bonus - diversity_discount

        return float(min(0.99, max(0.01, risk)))
