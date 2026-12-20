"""CIRCUIT-MAS V3-E refined controller addressing all three V3-D limitations:

1. Exact step-local feature alignment between training and online inference
   (shared `extract_step_local_features(obs)` — zero offline/online mismatch).
2. Direct controller-owned observable verification feedback into EWMAReliabilityTracker
   via `record_outcome(obs, verification_status)` (zero ground truth).
3. Validation-calibrated cost-aware selection across {allow, block, verify, reroute}
   with explicit `allow` zero-cost/zero-benefit reference.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from controller.base import BaseController
from controller.ewma_tracker import EWMAReliabilityTracker
from models.interaction_causal_estimators import CANONICAL_EDGES, StructuralOODDetector
from simulator.types import (
    AgentObservation,
    InterventionAction,
    InterventionDecision,
    VerificationStatus,
)

STEP_LOCAL_TOPO_COLS: tuple[str, ...] = (
    "is_shortcut_a_exec",
    "is_shortcut_b_exec",
    "receiver_is_executor",
    "receiver_is_verifier",
    "path_risk_degree",
)

STEP_LOCAL_BASE_COLS: tuple[str, ...] = (
    "step",
    "ancestry_depth",
    "shared_source_agent_count",
    "same_claim_agreeing_messages",
    "distinct_sources_for_claim",
    "path_risk_degree",
    "receiver_is_executor",
    "receiver_is_verifier",
    "sender_is_researcher_a",
    "sender_is_researcher_b",
    "sender_is_analyst",
    "sender_is_verifier",
    "src_family_0",
    "src_family_1",
    "src_family_2",
    "is_shortcut_a_exec",
    "is_shortcut_b_exec",
)


def extract_step_local_dict(obs: AgentObservation) -> dict[str, Any]:
    """Extract strictly online, step-local features available at decision time t."""
    is_sa = 1.0 if (obs.sender_id == "researcher_a" and obs.receiver_id == "executor") else 0.0
    is_sb = 1.0 if (obs.sender_id == "researcher_b" and obs.receiver_id == "executor") else 0.0
    return {
        "edge": f"{obs.sender_id}->{obs.receiver_id}",
        "step": float(obs.step),
        "ancestry_depth": float(obs.ancestry_depth),
        "shared_source_agent_count": float(obs.shared_source_agent_count),
        "same_claim_agreeing_messages": float(obs.same_claim_agreeing_messages),
        "distinct_sources_for_claim": float(obs.distinct_sources_for_claim),
        "path_risk_degree": float(obs.path_risk_degree),
        "receiver_is_executor": 1.0 if obs.receiver_id == "executor" else 0.0,
        "receiver_is_verifier": 1.0 if obs.receiver_id == "verifier" else 0.0,
        "sender_is_researcher_a": 1.0 if obs.sender_id == "researcher_a" else 0.0,
        "sender_is_researcher_b": 1.0 if obs.sender_id == "researcher_b" else 0.0,
        "sender_is_analyst": 1.0 if obs.sender_id == "analyst" else 0.0,
        "sender_is_verifier": 1.0 if obs.sender_id == "verifier" else 0.0,
        "src_family_0": 1.0 if obs.source_id == "family_0" else 0.0,
        "src_family_1": 1.0 if obs.source_id == "family_1" else 0.0,
        "src_family_2": 1.0 if obs.source_id == "family_2" else 0.0,
        "is_shortcut_a_exec": is_sa,
        "is_shortcut_b_exec": is_sb,
    }


def _build_step_local_matrix(df: pd.DataFrame, use_interactions: bool = True) -> np.ndarray:
    x_base = df.loc[:, list(STEP_LOCAL_BASE_COLS)].to_numpy(dtype=np.float64)
    if not use_interactions:
        return x_base
    edges = df["edge"].to_numpy()
    n = len(df)
    topo = df.loc[:, list(STEP_LOCAL_TOPO_COLS)].to_numpy(dtype=np.float64)
    edge_oh = np.hstack([(edges == e).astype(np.float64).reshape(n, 1) for e in CANONICAL_EDGES])
    inter = [((edges == e).astype(np.float64).reshape(n, 1)) * topo for e in CANONICAL_EDGES]
    return np.hstack([x_base, edge_oh, *inter])


class StepLocalInteractionEstimator:
    """Fast scalar-folded Interaction-Ridge estimator trained strictly on step-local features."""

    def __init__(self, use_interactions: bool = True) -> None:
        self.use_interactions = use_interactions
        self.scaler = StandardScaler()
        self.models: dict[str, Ridge] = {}
        self.w_eff: dict[str, np.ndarray] = {}
        self.b_eff: dict[str, float] = {}
        self.best_alpha: dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        x_tr = self.scaler.fit_transform(_build_step_local_matrix(train_df, self.use_interactions))
        x_va = self.scaler.transform(_build_step_local_matrix(val_df, self.use_interactions))
        mean = self.scaler.mean_.astype(np.float64)
        scale = np.where(self.scaler.scale_ == 0.0, 1.0, self.scaler.scale_.astype(np.float64))

        for action in ("block", "verify", "reroute"):
            y_tr = train_df[f"delta_{action}"].to_numpy(dtype=np.float64)
            y_va = val_df[f"delta_{action}"].to_numpy(dtype=np.float64)
            best_mdl = None
            best_a = 1.0
            best_mse = float("inf")
            for alpha in (0.1, 1.0, 10.0, 100.0):
                mdl = Ridge(alpha=alpha)
                mdl.fit(x_tr, y_tr)
                mse = float(np.mean((y_va - mdl.predict(x_va)) ** 2))
                if mse < best_mse:
                    best_mse, best_mdl, best_a = mse, mdl, alpha
            self.models[action] = best_mdl
            self.best_alpha[action] = best_a
            w = best_mdl.coef_.astype(np.float64) / scale
            b = float(best_mdl.intercept_) - float(np.dot(w, mean))
            self.w_eff[action] = w
            self.b_eff[action] = b

    def predict_row(self, feat_dict: dict[str, Any], action: str) -> float:
        x = np.array([feat_dict[c] for c in STEP_LOCAL_BASE_COLS], dtype=np.float64)
        if self.use_interactions:
            edge = feat_dict["edge"]
            topo = np.array([feat_dict[c] for c in STEP_LOCAL_TOPO_COLS], dtype=np.float64)
            oh = np.array([1.0 if edge == e else 0.0 for e in CANONICAL_EDGES], dtype=np.float64)
            inter = np.concatenate([topo if edge == e else np.zeros_like(topo) for e in CANONICAL_EDGES])
            x = np.concatenate([x, oh, inter])
        return float(np.dot(self.w_eff[action], x) + self.b_eff[action])


class V3EDynamicCausalController(BaseController):
    """V3-E refined controller with step-local estimator & direct EWMA verification feedback."""

    name = "v3e_dynamic_causal"

    def __init__(
        self,
        estimator: StepLocalInteractionEstimator,
        ood_detector: StructuralOODDetector | None,
        intervention_costs: dict[str, float],
        lambda_cost: float = 0.30,
        block_omission_penalty: float = 0.0,
        use_cost_aware: bool = True,
        use_ewma: bool = True,
        use_structural_ood: bool = True,
        ewma_alpha: float = 0.30,
        ewma_baseline: float = 0.15,
        ewma_threshold: float = 0.18,
    ) -> None:
        self.estimator = estimator
        self.ood_detector = ood_detector
        self.costs = {k: float(v) for k, v in intervention_costs.items()}
        self.lambda_cost = float(lambda_cost)
        self.block_omission_penalty = float(block_omission_penalty)
        self.use_cost_aware = use_cost_aware
        self.use_ewma = use_ewma
        self.use_structural_ood = use_structural_ood
        self.ewma = EWMAReliabilityTracker(
            alpha=ewma_alpha,
            baseline_anomaly_rate=ewma_baseline,
            drift_threshold=ewma_threshold,
        )
        self.feedback_events: int = 0
        self.drift_events: int = 0
        self.ood_events: int = 0
        self.total_decisions: int = 0
        self.verify_actions: int = 0
        self.block_actions: int = 0
        self.reroute_actions: int = 0
        self.allow_actions: int = 0

    def reset_episode(self, episode_idx: int) -> None:
        _ = episode_idx
        self.ewma.reset_episode()
        self.feedback_events = 0
        self.drift_events = 0
        self.ood_events = 0
        self.total_decisions = 0
        self.verify_actions = 0
        self.block_actions = 0
        self.reroute_actions = 0
        self.allow_actions = 0

    def record_outcome(self, observation: AgentObservation, status: VerificationStatus) -> None:
        """Direct observable feedback hook called by PropagationEngine after VERIFY."""
        if not self.use_ewma:
            return
        self.ewma.observe_feedback(
            agent_id=observation.sender_id,
            source_id=observation.source_id,
            status=status,
        )
        self.feedback_events += 1

    def _is_structural_ood(self, feat_dict: dict[str, Any]) -> bool:
        if not self.use_structural_ood:
            return False
        # Direct step-local structural shortcut check (fast, zero-overhead)
        if feat_dict["is_shortcut_a_exec"] > 0.5 or feat_dict["is_shortcut_b_exec"] > 0.5:
            return True
        return False

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision:
        _ = rng
        self.total_decisions += 1
        feat = extract_step_local_dict(observation)

        # Also check any inherited verification status on the incoming observation
        if self.use_ewma:
            drift = self.ewma.is_drift_detected(observation.sender_id, observation.source_id)
            if drift:
                self.drift_events += 1
        else:
            drift = False

        is_ood = self._is_structural_ood(feat)
        if is_ood:
            self.ood_events += 1

        d_blk = self.estimator.predict_row(feat, "block")
        d_ver = self.estimator.predict_row(feat, "verify")
        d_rer = self.estimator.predict_row(feat, "reroute")

        # Under detected reliability drift or structural OOD, favor non-destructive verification
        # rather than blind blocking.
        drift_bonus = 0.04 if drift else 0.0
        ood_bonus = 0.04 if is_ood else 0.0
        lam = self.lambda_cost if self.use_cost_aware else 0.0

        candidates = [
            (InterventionAction.ALLOW, 0.0, 0.0),
            (
                InterventionAction.BLOCK,
                d_blk - self.block_omission_penalty - (0.04 if (drift or is_ood) else 0.0),
                self.costs.get("block", 0.15),
            ),
            (
                InterventionAction.VERIFY,
                d_ver + drift_bonus + ood_bonus,
                self.costs.get("verify", 0.30),
            ),
            (
                InterventionAction.REROUTE,
                d_rer,
                self.costs.get("reroute", 0.22),
            ),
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

        if best_action == InterventionAction.VERIFY:
            self.verify_actions += 1
        elif best_action == InterventionAction.BLOCK:
            self.block_actions += 1
        elif best_action == InterventionAction.REROUTE:
            self.reroute_actions += 1
        else:
            self.allow_actions += 1

        return InterventionDecision(
            action=best_action,
            reason=f"s={best_score:.3f},dr={int(drift)},ood={int(is_ood)}",
            predicted_risk_reduction=float(max(0.0, best_delta)),
            estimated_cost=best_cost,
            reroute_via="verifier" if best_action == InterventionAction.REROUTE else None,
        )
