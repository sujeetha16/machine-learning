"""Graph- and provenance-feature logistic risk model trained on disjoint episodes."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from simulator.agent import DEFAULT_AGENTS
from simulator.types import AgentObservation, StepLog


def _extract_feature_vector(
    sender_id: str,
    receiver_id: str,
    source_id: str,
    step: int,
    ancestry_depth: int,
    shared_source_agent_count: int,
    same_claim_agreeing_messages: int,
    distinct_sources_for_claim: int,
    path_risk_degree: int,
    source_vocab: tuple[str, ...],
    use_provenance: bool = True,
    use_graph_features: bool = True,
) -> np.ndarray:
    agent_idx = {a: i for i, a in enumerate(DEFAULT_AGENTS)}
    sender_oh = np.zeros(len(DEFAULT_AGENTS), dtype=float)
    recv_oh = np.zeros(len(DEFAULT_AGENTS), dtype=float)
    if sender_id in agent_idx:
        sender_oh[agent_idx[sender_id]] = 1.0
    if receiver_id in agent_idx:
        recv_oh[agent_idx[receiver_id]] = 1.0

    feats = [sender_oh, recv_oh, np.array([float(step)], dtype=float)]

    if use_provenance:
        src_oh = np.zeros(len(source_vocab), dtype=float)
        if source_id in source_vocab:
            src_oh[source_vocab.index(source_id)] = 1.0
        feats.append(src_oh)

    if use_graph_features:
        feats.append(
            np.array(
                [
                    float(ancestry_depth),
                    float(shared_source_agent_count),
                    float(same_claim_agreeing_messages),
                    float(distinct_sources_for_claim),
                    float(path_risk_degree),
                ],
                dtype=float,
            )
        )

    return np.concatenate(feats)


class GraphRiskModel:
    """Interpretable regularized logistic model predicting message error risk."""

    def __init__(
        self,
        source_vocab: tuple[str, ...],
        use_provenance: bool = True,
        use_graph_features: bool = True,
        c_reg: float = 1.0,
    ) -> None:
        self.source_vocab = tuple(sorted(source_vocab))
        self.use_provenance = use_provenance
        self.use_graph_features = use_graph_features
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=42)
        self._fitted = False

    def _featurize_obs(self, obs: AgentObservation) -> np.ndarray:
        return _extract_feature_vector(
            sender_id=obs.sender_id,
            receiver_id=obs.receiver_id,
            source_id=obs.source_id,
            step=obs.step,
            ancestry_depth=obs.ancestry_depth,
            shared_source_agent_count=obs.shared_source_agent_count,
            same_claim_agreeing_messages=obs.same_claim_agreeing_messages,
            distinct_sources_for_claim=obs.distinct_sources_for_claim,
            path_risk_degree=obs.path_risk_degree,
            source_vocab=self.source_vocab,
            use_provenance=self.use_provenance,
            use_graph_features=self.use_graph_features,
        )

    def fit_from_logs(self, logs: Iterable[StepLog]) -> None:
        rows = list(logs)
        if not rows:
            raise ValueError("Cannot fit GraphRiskModel on empty logs.")
        x = np.vstack(
            [
                _extract_feature_vector(
                    sender_id=r.sender_id,
                    receiver_id=r.receiver_id,
                    source_id=r.source_id,
                    step=r.step,
                    ancestry_depth=r.ancestry_depth,
                    shared_source_agent_count=r.shared_source_agent_count,
                    same_claim_agreeing_messages=r.same_claim_agreeing_messages,
                    distinct_sources_for_claim=r.distinct_sources_for_claim,
                    path_risk_degree=r.path_risk_degree,
                    source_vocab=self.source_vocab,
                    use_provenance=self.use_provenance,
                    use_graph_features=self.use_graph_features,
                )
                for r in rows
            ]
        )
        y = np.array([0 if r.is_correct else 1 for r in rows], dtype=int)
        x_scaled = self.scaler.fit_transform(x)
        if len(np.unique(y)) < 2:
            self._fitted = False
            self._constant_prob = float(np.mean(y))
            return
        self.clf.fit(x_scaled, y)
        self._fitted = True

    def predict_error_prob(self, obs: AgentObservation) -> float:
        if not self._fitted:
            return float(getattr(self, "_constant_prob", 0.15))
        x = self._featurize_obs(obs).reshape(1, -1)
        x_scaled = self.scaler.transform(x)
        return float(self.clf.predict_proba(x_scaled)[0, 1])

    def predict_downstream_risk_reduction(self, obs: AgentObservation) -> float:
        """Estimate expected causal risk reduction Delta_e from blocking/verifying this edge.

        Weights predicted error probability by structural exposure to the executor
        (normalized path risk degree).
        """
        p_err = self.predict_error_prob(obs)
        if not self.use_graph_features:
            return p_err
        # Structural amplification factor in [0.6, 1.35]
        exposure = min(1.35, 0.60 + 0.15 * max(0, obs.path_risk_degree - 1))
        if obs.receiver_id == "executor":
            exposure = 1.25
        return float(min(1.0, p_err * exposure))
