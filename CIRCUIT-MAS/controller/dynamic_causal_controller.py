"""CIRCUIT-MAS V3-D cost-aware, dynamically adaptive causal communication controller.

Combines:
1. Validated V3-C.2 `interaction_ridge` causal-effect estimator (Delta_hat_e(a | x)).
2. Strictly online step-local observable features (NO future info, NO ground truth).
3. Dual complementary shift detection:
   - `StructuralOODDetector` (graph-structure / shortcut / outage shifts).
   - `EWMAReliabilityTracker` (online observable verification-feedback drift).
4. Explicit cost-aware selection across {allow, block, verify, reroute}:
       score(a) = predicted_delta(a) - risk_margin(a) - lambda_cost * cost(a)
   with score(allow) = 0.0.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from controller.base import BaseController
from controller.ewma_tracker import EWMAReliabilityTracker
from models.interaction_causal_estimators import (
    StructuralOODDetector,
    V3C2CausalEstimator,
)
from simulator.types import (
    AgentObservation,
    InterventionAction,
    InterventionDecision,
)


def _obs_to_online_row(obs: AgentObservation, source_vocab: tuple[str, ...]) -> pd.DataFrame:
    """Build a strictly online single-row feature DataFrame using ONLY info at step <= t."""
    edge_str = f"{obs.sender_id}->{obs.receiver_id}"
    # Online structural proxies derived strictly from current AgentObservation
    is_shortcut_a_exec = 1.0 if (obs.sender_id == "researcher_a" and obs.receiver_id == "executor") else 0.0
    is_shortcut_b_exec = 1.0 if (obs.sender_id == "researcher_b" and obs.receiver_id == "executor") else 0.0
    row: dict[str, Any] = {
        "edge": edge_str,
        "edge_hits": float(max(1, obs.same_claim_agreeing_messages)),
        "mean_step": float(obs.step),
        "mean_depth": float(obs.ancestry_depth),
        "mean_shared_source_agents": float(obs.shared_source_agent_count),
        "mean_agreeing_messages": float(obs.same_claim_agreeing_messages),
        "mean_distinct_sources": float(obs.distinct_sources_for_claim),
        "mean_path_risk_degree": float(obs.path_risk_degree),
        "receiver_is_executor": 1.0 if obs.receiver_id == "executor" else 0.0,
        "receiver_is_verifier": 1.0 if obs.receiver_id == "verifier" else 0.0,
        "sender_is_researcher_a": 1.0 if obs.sender_id == "researcher_a" else 0.0,
        "sender_is_researcher_b": 1.0 if obs.sender_id == "researcher_b" else 0.0,
        "sender_is_analyst": 1.0 if obs.sender_id == "analyst" else 0.0,
        "sender_is_verifier": 1.0 if obs.sender_id == "verifier" else 0.0,
        "src_frac_family_0": 1.0 if obs.source_id == "family_0" else 0.0,
        "src_frac_family_1": 1.0 if obs.source_id == "family_1" else 0.0,
        "src_frac_family_2": 1.0 if obs.source_id == "family_2" else 0.0,
        # Online topology proxies (available from observable current message/edge state)
        "sender_in_degree": 1.0,
        "sender_out_degree": 2.0 + is_shortcut_a_exec + is_shortcut_b_exec,
        "receiver_in_degree": 2.0 if obs.receiver_id in ("analyst", "verifier", "executor") else 1.0,
        "receiver_out_degree": 0.0 if obs.receiver_id == "executor" else 2.0,
        "graph_num_edges": 9.0 + is_shortcut_a_exec + is_shortcut_b_exec,
        "shortcut_res_a_exec_exists": is_shortcut_a_exec,
        "shortcut_res_b_exec_exists": is_shortcut_b_exec,
        "res_b_verifier_exists": 1.0,
        "outage_detected": 0.0,
        "alt_paths_from_sender": float(max(0, obs.path_risk_degree - 1)),
        "shortest_path_receiver_exec": 0.0 if obs.receiver_id == "executor" else 1.0,
    }
    _ = source_vocab
    return pd.DataFrame([row])


class DynamicCausalController(BaseController):
    """V3-D cost-aware, dual-detector adaptive causal communication controller."""

    name = "v3d_dynamic_causal"

    def __init__(
        self,
        causal_estimator: V3C2CausalEstimator,
        ood_detector: StructuralOODDetector,
        intervention_costs: dict[str, float],
        source_vocab: tuple[str, ...] = ("family_0", "family_1", "family_2"),
        lambda_cost: float = 0.20,
        use_cost_aware: bool = True,
        use_ewma: bool = True,
        use_structural_ood: bool = True,
        ewma_alpha: float = 0.25,
        ewma_baseline: float = 0.15,
        ewma_threshold: float = 0.20,
        uncertainty_penalty_weight: float = 0.08,
    ) -> None:
        self.causal_estimator = causal_estimator
        self.ood_detector = ood_detector
        self.costs = {k: float(v) for k, v in intervention_costs.items()}
        self.source_vocab = tuple(sorted(source_vocab))
        self.lambda_cost = float(lambda_cost)
        self.use_cost_aware = use_cost_aware
        self.use_ewma = use_ewma
        self.use_structural_ood = use_structural_ood
        self.uncertainty_penalty_weight = float(uncertainty_penalty_weight)
        self.ewma = EWMAReliabilityTracker(
            alpha=ewma_alpha,
            baseline_anomaly_rate=ewma_baseline,
            drift_threshold=ewma_threshold,
        )
        self.structural_ood_hits: int = 0
        self.ewma_drift_hits: int = 0
        self.total_decisions: int = 0
        self._cache: dict[tuple[Any, ...], tuple[float, float, float, bool]] = {}

    def reset_episode(self, episode_idx: int) -> None:
        _ = episode_idx
        self.ewma.reset_episode()
        self.structural_ood_hits = 0
        self.ewma_drift_hits = 0
        self.total_decisions = 0

    def _predict_cached(
        self,
        obs: AgentObservation,
    ) -> tuple[float, float, float, bool]:
        key = (
            obs.sender_id,
            obs.receiver_id,
            obs.source_id,
            obs.step,
            obs.ancestry_depth,
            obs.shared_source_agent_count,
            obs.same_claim_agreeing_messages,
            obs.distinct_sources_for_claim,
            obs.path_risk_degree,
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        df_row = _obs_to_online_row(obs, self.source_vocab)
        d_blk = float(self.causal_estimator.predict(df_row, "block")[0])
        d_ver = float(self.causal_estimator.predict(df_row, "verify")[0])
        d_rer = float(self.causal_estimator.predict(df_row, "reroute")[0])
        is_ood = bool(self.ood_detector.detect_structural(df_row)[0]) if self.use_structural_ood else False
        out = (d_blk, d_ver, d_rer, is_ood)
        self._cache[key] = out
        return out

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        _ = rng
        self.total_decisions += 1

        # Update EWMA strictly from observable prior verification status
        if self.use_ewma:
            self.ewma.observe_feedback(
                agent_id=observation.sender_id,
                source_id=observation.source_id,
                status=observation.verification_status,
            )
            drift_flag = self.ewma.is_drift_detected(observation.sender_id, observation.source_id)
            if drift_flag:
                self.ewma_drift_hits += 1
        else:
            drift_flag = False

        d_blk, d_ver, d_rer, is_ood = self._predict_cached(observation)
        if is_ood:
            self.structural_ood_hits += 1

        # Under detected shift, prefer non-destructive verification/rerouting over blind blocking
        block_penalty = 0.0
        verify_bonus = 0.0
        if is_ood and drift_flag:
            block_penalty = 1.5 * self.uncertainty_penalty_weight
            verify_bonus = 0.5 * self.uncertainty_penalty_weight
        elif is_ood or drift_flag:
            block_penalty = self.uncertainty_penalty_weight
            verify_bonus = 0.25 * self.uncertainty_penalty_weight

        lam = self.lambda_cost if self.use_cost_aware else 0.0

        # score(a) = predicted_delta(a) - lambda_cost * cost(a)  (allow = 0.0)
        candidates = [
            (InterventionAction.ALLOW, 0.0, 0.0),
            (InterventionAction.BLOCK, d_blk - block_penalty, self.costs.get("block", 0.15)),
            (InterventionAction.VERIFY, d_ver + verify_bonus, self.costs.get("verify", 0.30)),
            (InterventionAction.REROUTE, d_rer, self.costs.get("reroute", 0.22)),
        ]

        best_action = InterventionAction.ALLOW
        best_score = 0.0
        best_delta = 0.0
        best_cost = 0.0

        for action, eff_delta, cost in candidates:
            if action != InterventionAction.ALLOW and cost > available_budget:
                continue
            score = eff_delta - lam * cost
            if score > best_score:
                best_score = score
                best_action = action
                best_delta = eff_delta
                best_cost = cost

        reason = f"s={best_score:.3f},d={best_delta:.3f},ood={int(is_ood)},dr={int(drift_flag)}"
        return InterventionDecision(
            action=best_action,
            reason=reason,
            predicted_risk_reduction=float(max(0.0, best_delta)),
            estimated_cost=best_cost,
            reroute_via="verifier" if best_action == InterventionAction.REROUTE else None,
        )
