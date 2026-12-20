"""V3-C.2 interaction-aware causal-effect estimators, decision metrics, and structural OOD detector.

All features are strictly derived from the pre-existing 27 observable pre-intervention
columns (EXTENDED_FEATURE_COLUMNS). No ground-truth or post-intervention information is used.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from experiments.generate_causal_dataset import EXTENDED_FEATURE_COLUMNS

ACTIONS: tuple[str, ...] = ("block", "verify", "reroute")
ALL_DECISION_ACTIONS: tuple[str, ...] = ("allow", "block", "verify", "reroute")

# Topology context columns interacted with edge identity to allow conditional sign reversal
INTERACTION_TOPO_COLS: tuple[str, ...] = (
    "shortcut_res_a_exec_exists",
    "shortcut_res_b_exec_exists",
    "res_b_verifier_exists",
    "outage_detected",
    "graph_num_edges",
    "alt_paths_from_sender",
    "shortest_path_receiver_exec",
)

# Canonical observable edge pairs (derived strictly from sender_is_* / receiver_is_* indicators)
CANONICAL_EDGES: tuple[str, ...] = (
    "researcher_a->analyst",
    "researcher_b->analyst",
    "researcher_a->verifier",
    "researcher_b->verifier",
    "analyst->verifier",
    "verifier->executor",
    "analyst->executor",
)

BINARY_TOPO_COLS: tuple[str, ...] = (
    "shortcut_res_a_exec_exists",
    "shortcut_res_b_exec_exists",
    "res_b_verifier_exists",
    "outage_detected",
)

STRUCTURAL_RANGE_COLS: tuple[str, ...] = (
    "graph_num_edges",
    "sender_out_degree",
    "receiver_in_degree",
    "alt_paths_from_sender",
    "shortest_path_receiver_exec",
)


def build_base_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return the preserved 27-column observable feature matrix."""
    return df.loc[:, list(EXTENDED_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)


def build_interaction_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build 27 base features + (edge_id x topology_context) interaction terms.

    Mathematically enables conditional sign reversal:
        Delta_hat(e, s) = (beta_e + gamma_e . s) + w . x
    """
    x_base = build_base_matrix(df)
    n = len(df)
    topo_mat = df.loc[:, list(INTERACTION_TOPO_COLS)].to_numpy(dtype=np.float64)
    edges = df["edge"].to_numpy()
    inter_blocks = []
    for e_name in CANONICAL_EDGES:
        mask = (edges == e_name).astype(np.float64).reshape(n, 1)
        inter_blocks.append(mask * topo_mat)
    # Also include edge one-hots explicitly so Ridge regularizes edge intercepts cleanly
    edge_oh = np.hstack([(edges == e_name).astype(np.float64).reshape(n, 1) for e_name in CANONICAL_EDGES])
    return np.hstack([x_base, edge_oh, *inter_blocks])


class V3C2CausalEstimator:
    """Unified wrapper supporting Ridge, Lasso, Interaction-Ridge, RandomForest, and HistGBR."""

    def __init__(self, model_name: str) -> None:
        if model_name not in ("ridge", "lasso", "interaction_ridge", "random_forest", "hist_gb"):
            raise ValueError(f"Unsupported model_name: {model_name}")
        self.model_name = model_name
        self.use_interactions = model_name == "interaction_ridge"
        self.scaler = StandardScaler()
        self.models: dict[str, Any] = {}
        self.best_param: dict[str, Any] = {}
        self.resid_q90: dict[str, float] = {}
        self.resid_q90_ood: dict[str, float] = {}

    def _featurize(self, df: pd.DataFrame) -> np.ndarray:
        return build_interaction_matrix(df) if self.use_interactions else build_base_matrix(df)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        x_tr_raw = self._featurize(train_df)
        x_va_raw = self._featurize(val_df)

        if self.model_name in ("ridge", "lasso", "interaction_ridge"):
            x_tr = self.scaler.fit_transform(x_tr_raw)
            x_va = self.scaler.transform(x_va_raw)
        else:
            x_tr = x_tr_raw
            x_va = x_va_raw

        for a in ACTIONS:
            y_tr = train_df[f"delta_{a}"].to_numpy(dtype=np.float64)
            y_va = val_df[f"delta_{a}"].to_numpy(dtype=np.float64)

            best_mdl = None
            best_p: Any = None
            best_mse = float("inf")

            if self.model_name in ("ridge", "interaction_ridge"):
                for alpha in (0.1, 1.0, 10.0, 100.0):
                    mdl = Ridge(alpha=alpha)
                    mdl.fit(x_tr, y_tr)
                    mse = float(np.mean((y_va - mdl.predict(x_va)) ** 2))
                    if mse < best_mse:
                        best_mse, best_mdl, best_p = mse, mdl, alpha
            elif self.model_name == "lasso":
                for alpha in (0.0005, 0.002, 0.01, 0.05):
                    mdl = Lasso(alpha=alpha, max_iter=5000)
                    mdl.fit(x_tr, y_tr)
                    mse = float(np.mean((y_va - mdl.predict(x_va)) ** 2))
                    if mse < best_mse:
                        best_mse, best_mdl, best_p = mse, mdl, alpha
            elif self.model_name == "random_forest":
                for depth in (4, 8):
                    mdl = RandomForestRegressor(
                        n_estimators=80,
                        max_depth=depth,
                        min_samples_leaf=5,
                        random_state=42,
                        n_jobs=1,
                    )
                    mdl.fit(x_tr, y_tr)
                    mse = float(np.mean((y_va - mdl.predict(x_va)) ** 2))
                    if mse < best_mse:
                        best_mse, best_mdl, best_p = mse, mdl, depth
            elif self.model_name == "hist_gb":
                for depth in (3, 6):
                    mdl = HistGradientBoostingRegressor(
                        max_depth=depth,
                        l2_regularization=1.0,
                        max_iter=100,
                        random_state=42,
                    )
                    mdl.fit(x_tr, y_tr)
                    mse = float(np.mean((y_va - mdl.predict(x_va)) ** 2))
                    if mse < best_mse:
                        best_mse, best_mdl, best_p = mse, mdl, depth

            self.models[a] = best_mdl
            self.best_param[a] = best_p
            abs_resid = np.abs(y_va - best_mdl.predict(x_va))
            self.resid_q90[a] = float(np.quantile(abs_resid, 0.90))
            # Split-conformal finite-sample correction quantile
            n_val = len(abs_resid)
            q_level = min(1.0, np.ceil((n_val + 1) * 0.90) / max(1, n_val))
            self.resid_q90_ood[a] = float(np.quantile(abs_resid, q_level))

    def predict(self, df: pd.DataFrame, action: str) -> np.ndarray:
        x_raw = self._featurize(df)
        x = self.scaler.transform(x_raw) if self.model_name in ("ridge", "lasso", "interaction_ridge") else x_raw
        return np.asarray(self.models[action].predict(x), dtype=np.float64)


class StructuralOODDetector:
    """Dedicated structural OOD detector checking unseen binary topology states and ranges."""

    def __init__(self) -> None:
        self.seen_binary_states: set[tuple[int, ...]] = set()
        self.col_ranges: dict[str, tuple[float, float]] = {}
        self.l2_scaler = StandardScaler()
        self.l2_p95: float = 0.0

    def _binary_tuples(self, df: pd.DataFrame) -> list[tuple[int, ...]]:
        mat = (df.loc[:, list(BINARY_TOPO_COLS)].to_numpy(dtype=np.float64) > 0.5).astype(int)
        return [tuple(int(v) for v in row) for row in mat]

    def fit(self, train_df: pd.DataFrame) -> None:
        self.seen_binary_states = set(self._binary_tuples(train_df))
        for col in STRUCTURAL_RANGE_COLS:
            vals = train_df[col].to_numpy(dtype=np.float64)
            self.col_ranges[col] = (float(np.min(vals)), float(np.max(vals)))
        x_l2 = self.l2_scaler.fit_transform(build_base_matrix(train_df))
        self.l2_p95 = float(np.quantile(np.linalg.norm(x_l2, axis=1), 0.95))

    def detect_structural(self, df: pd.DataFrame) -> np.ndarray:
        """Return boolean mask: True if unseen binary topology state or out-of-range degree/path."""
        bin_tuples = self._binary_tuples(df)
        unseen_bin = np.array([t not in self.seen_binary_states for t in bin_tuples], dtype=bool)
        oor = np.zeros(len(df), dtype=bool)
        for col, (lo, hi) in self.col_ranges.items():
            vals = df[col].to_numpy(dtype=np.float64)
            oor |= (vals < lo - 1e-9) | (vals > hi + 1e-9)
        return unseen_bin | oor

    def detect_l2(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x_l2 = self.l2_scaler.transform(build_base_matrix(df))
        dists = np.linalg.norm(x_l2, axis=1)
        return dists > self.l2_p95, dists


def compute_decision_metrics(
    df: pd.DataFrame,
    preds: dict[str, np.ndarray],
) -> dict[str, float]:
    """Evaluate decision quality with ALLOW as the explicit zero-effect reference action.

    Delta_e(allow) = 0.0.
    """
    n = len(df)
    true_mat = np.column_stack(
        [
            np.zeros(n, dtype=np.float64),
            df["delta_block"].to_numpy(dtype=np.float64),
            df["delta_verify"].to_numpy(dtype=np.float64),
            df["delta_reroute"].to_numpy(dtype=np.float64),
        ]
    )
    pred_mat = np.column_stack(
        [
            np.zeros(n, dtype=np.float64),
            np.asarray(preds["block"], dtype=np.float64),
            np.asarray(preds["verify"], dtype=np.float64),
            np.asarray(preds["reroute"], dtype=np.float64),
        ]
    )

    true_best_idx = np.argmax(true_mat, axis=1)
    pred_best_idx = np.argmax(pred_mat, axis=1)

    row_idx = np.arange(n)
    oracle_benefit = true_mat[row_idx, true_best_idx]
    chosen_benefit = true_mat[row_idx, pred_best_idx]
    regret = oracle_benefit - chosen_benefit

    best_action_acc = float(np.mean(true_best_idx == pred_best_idx))
    policy_regret = float(np.mean(regret))
    intervened = pred_best_idx != 0
    incorrect_int = intervened & (chosen_benefit < -1e-12)
    incorrect_int_rate = float(np.mean(incorrect_int))
    allow_opt_mask = true_best_idx == 0
    allow_opt_acc = float(np.mean(pred_best_idx[allow_opt_mask] == 0)) if np.any(allow_opt_mask) else 1.0

    # Positive-effect precision & recall for block (most failure-prone action)
    yt_b = true_mat[:, 1]
    yp_b = pred_mat[:, 1]
    tp = int(np.sum((yt_b > 0) & (yp_b > 0)))
    pp = int(np.sum(yp_b > 0))
    ap = int(np.sum(yt_b > 0))
    pos_prec = float(tp / pp) if pp > 0 else 0.0
    pos_rec = float(tp / ap) if ap > 0 else 0.0

    return {
        "best_action_accuracy": best_action_acc,
        "policy_regret": policy_regret,
        "mean_chosen_benefit": float(np.mean(chosen_benefit)),
        "mean_oracle_benefit": float(np.mean(oracle_benefit)),
        "incorrect_intervention_rate": incorrect_int_rate,
        "allow_optimal_accuracy": allow_opt_acc,
        "block_pos_precision": pos_prec,
        "block_pos_recall": pos_rec,
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q90: float,
) -> dict[str, float]:
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    if y_true.size < 2 or np.allclose(y_true, y_true[0]) or np.allclose(y_pred, y_pred[0]):
        rho = 0.0
    else:
        r = stats.spearmanr(y_true, y_pred).statistic
        rho = 0.0 if np.isnan(r) else float(r)
    nz = np.abs(y_true) > 1e-12
    sign_acc = float(np.mean(np.sign(y_true[nz]) == np.sign(y_pred[nz]))) if np.any(nz) else 1.0
    pi90 = float(np.mean(np.abs(err) <= q90))
    return {"mae": mae, "rmse": rmse, "spearman_rho": rho, "sign_accuracy": sign_acc, "pi90_coverage": pi90}
