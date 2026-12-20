"""Online EWMA reliability and verification-feedback tracker (strictly observable inputs).

Monitors observable verification outcomes ONLY (VERIFIED_INVALID vs VERIFIED_VALID).
Zero ground-truth correctness labels are ever accessed.
"""

from __future__ import annotations

from collections import defaultdict

from simulator.types import VerificationStatus


class EWMAReliabilityTracker:
    """Tracks EWMA anomaly rate per agent and per source family using observable feedback."""

    def __init__(
        self,
        alpha: float = 0.25,
        baseline_anomaly_rate: float = 0.15,
        drift_threshold: float = 0.20,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha must be in (0, 1].")
        self.alpha = float(alpha)
        self.baseline_anomaly_rate = float(baseline_anomaly_rate)
        self.drift_threshold = float(drift_threshold)
        self.agent_ewma: dict[str, float] = defaultdict(lambda: self.baseline_anomaly_rate)
        self.source_ewma: dict[str, float] = defaultdict(lambda: self.baseline_anomaly_rate)
        self.num_updates: int = 0
        self.num_drift_flags: int = 0

    def reset_episode(self) -> None:
        self.agent_ewma.clear()
        self.source_ewma.clear()
        self.num_updates = 0
        self.num_drift_flags = 0

    def observe_feedback(
        self,
        agent_id: str,
        source_id: str,
        status: VerificationStatus,
    ) -> None:
        """Update EWMA strictly from observable VerificationStatus feedback."""
        if status == VerificationStatus.VERIFIED_INVALID:
            obs_err = 1.0
        elif status == VerificationStatus.VERIFIED_VALID:
            obs_err = 0.0
        else:
            return
        a = self.alpha
        self.agent_ewma[agent_id] = (1.0 - a) * self.agent_ewma[agent_id] + a * obs_err
        self.source_ewma[source_id] = (1.0 - a) * self.source_ewma[source_id] + a * obs_err
        self.num_updates += 1

    def anomaly_score(self, agent_id: str, source_id: str) -> float:
        """Return max EWMA anomaly score across sender agent and source family."""
        return float(max(self.agent_ewma[agent_id], self.source_ewma[source_id]))

    def is_drift_detected(self, agent_id: str, source_id: str) -> bool:
        """Flag drift when EWMA exceeds baseline + drift_threshold."""
        flagged = self.anomaly_score(agent_id, source_id) > (
            self.baseline_anomaly_rate + self.drift_threshold
        )
        if flagged:
            self.num_drift_flags += 1
        return bool(flagged)
