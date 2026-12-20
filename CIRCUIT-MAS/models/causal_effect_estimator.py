"""Action-specific causal intervention-effect estimators for CIRCUIT-MAS V3-C.

Predicts:
    Delta_hat_e(a | x) = E_hat[L_total | do(e = allow), x] - E_hat[L_total | do(e = a), x]
for a in {"block", "verify", "reroute"} using strictly pre-intervention observable features x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from experiments.generate_causal_dataset import FEATURE_COLUMNS

ACTIONS: tuple[str, ...] = ("block", "verify", "reroute")


def _extract_x(df, feature_cols: tuple[str, ...] = FEATURE_COLUMNS) -> np.ndarray:
    return df.loc[:, list(feature_cols)].to_numpy(dtype=np.float64)


class MeanEffectBaseline:
    """Predicts the constant training-mean causal effect per action."""

    name = "mean_baseline"

    def __init__(self) -> None:
        self.means: dict[str, float] = {}
        self.resid_q90: dict[str, float] = {}

    def fit(self, train_df, val_df=None) -> None:
        for a in ACTIONS:
            y = train_df[f"delta_{a}"].to_numpy(dtype=np.float64)
            m = float(np.mean(y))
            self.means[a] = m
            self.resid_q90[a] = float(np.quantile(np.abs(y - m), 0.90))

    def predict(self, df, action: str) -> np.ndarray:
        return np.full(len(df), self.means[action], dtype=np.float64)


class ClaimErrorProbBaseline:
    """Uses an edge's observable risk proxy (source-weighted proxy) as effect prediction."""

    name = "claim_error_proxy"

    def __init__(self) -> None:
        self.scale: dict[str, float] = {}
        self.resid_q90: dict[str, float] = {}

    def _raw_proxy(self, df) -> np.ndarray:
        # Observable-only heuristic combining shared-source count and source fractions
        s_cnt = df["mean_shared_source_agents"].to_numpy(dtype=np.float64)
        f1 = df["src_frac_family_1"].to_numpy(dtype=np.float64)
        return np.clip(0.15 + 0.12 * f1 + 0.04 * np.maximum(0.0, s_cnt - 1.0), 0.0, 1.0)

    def fit(self, train_df, val_df=None) -> None:
        proxy = self._raw_proxy(train_df)
        denom = float(np.mean(proxy)) + 1e-9
        for a in ACTIONS:
            y = train_df[f"delta_{a}"].to_numpy(dtype=np.float64)
            s = float(np.mean(y)) / denom
            self.scale[a] = s
            pred = proxy * s
            self.resid_q90[a] = float(np.quantile(np.abs(y - pred), 0.90))

    def predict(self, df, action: str) -> np.ndarray:
        return self._raw_proxy(df) * self.scale[action]


class V2HeuristicBaseline:
    """V2-style path-risk-degree heuristic scaled per action on training data."""

    name = "v2_heuristic"

    def __init__(self) -> None:
        self.coef: dict[str, float] = {}
        self.resid_q90: dict[str, float] = {}

    def _raw_score(self, df) -> np.ndarray:
        deg = df["mean_path_risk_degree"].to_numpy(dtype=np.float64)
        is_exec = df["receiver_is_executor"].to_numpy(dtype=np.float64)
        return np.where(is_exec > 0.5, 1.25, np.minimum(1.30, 0.70 + 0.15 * np.maximum(0.0, deg - 1.0)))

    def fit(self, train_df, val_df=None) -> None:
        raw = self._raw_score(train_df)
        denom = float(np.dot(raw, raw)) + 1e-9
        for a in ACTIONS:
            y = train_df[f"delta_{a}"].to_numpy(dtype=np.float64)
            c = float(np.dot(raw, y)) / denom
            self.coef[a] = c
            self.resid_q90[a] = float(np.quantile(np.abs(y - raw * c), 0.90))

    def predict(self, df, action: str) -> np.ndarray:
        return self._raw_score(df) * self.coef[action]


class ActionSpecificLinearEstimator:
    """Separate regularized linear model (Ridge or Lasso) per intervention action.

    Hyperparameter alpha is selected strictly on the validation set (`val_df`).
    """

    def __init__(
        self,
        model_type: str = "ridge",
        alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
        feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    ) -> None:
        if model_type not in ("ridge", "lasso"):
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.model_type = model_type
        self.name = f"causal_{model_type}"
        self.alphas = alphas
        self.feature_cols = feature_cols
        self.scaler = StandardScaler()
        self.models: dict[str, Any] = {}
        self.best_alpha: dict[str, float] = {}
        self.resid_q90: dict[str, float] = {}

    def fit(self, train_df, val_df=None) -> None:
        x_tr = self.scaler.fit_transform(_extract_x(train_df, self.feature_cols))
        x_va = (
            self.scaler.transform(_extract_x(val_df, self.feature_cols))
            if val_df is not None and len(val_df) > 0
            else None
        )

        for a in ACTIONS:
            y_tr = train_df[f"delta_{a}"].to_numpy(dtype=np.float64)
            y_va = (
                val_df[f"delta_{a}"].to_numpy(dtype=np.float64)
                if x_va is not None
                else None
            )

            best_model = None
            best_a = self.alphas[0]
            best_mse = float("inf")
            for alpha in self.alphas:
                if self.model_type == "ridge":
                    mdl = Ridge(alpha=float(alpha))
                else:
                    mdl = Lasso(alpha=float(alpha) * 0.001, max_iter=5000)
                mdl.fit(x_tr, y_tr)
                if x_va is not None and y_va is not None:
                    pred_va = mdl.predict(x_va)
                    mse = float(np.mean((y_va - pred_va) ** 2))
                else:
                    mse = float(np.mean((y_tr - mdl.predict(x_tr)) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_model = mdl
                    best_a = float(alpha)

            self.models[a] = best_model
            self.best_alpha[a] = best_a
            ref_x = x_va if x_va is not None else x_tr
            ref_y = y_va if y_va is not None else y_tr
            pred_ref = best_model.predict(ref_x)
            self.resid_q90[a] = float(np.quantile(np.abs(ref_y - pred_ref), 0.90))

    def predict(self, df, action: str) -> np.ndarray:
        x = self.scaler.transform(_extract_x(df, self.feature_cols))
        return np.asarray(self.models[action].predict(x), dtype=np.float64)


@dataclass(frozen=True)
class CausalMetrics:
    mae: float
    rmse: float
    spearman_rho: float
    sign_accuracy: float
    top2_precision: float
    top2_recall: float
    pi90_coverage: float


def evaluate_causal_predictions(
    df,
    action: str,
    y_pred: np.ndarray,
    resid_q90: float,
    top_k: int = 2,
) -> dict[str, float]:
    """Compute full V3-C evaluation metrics for action-specific Delta_e predictions."""
    y_true = df[f"delta_{action}"].to_numpy(dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = y_true - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    if y_true.size < 2 or np.allclose(y_true, y_true[0]) or np.allclose(yp, yp[0]):
        rho = 0.0
    else:
        r = stats.spearmanr(y_true, yp).statistic
        rho = 0.0 if np.isnan(r) else float(r)

    # Sign accuracy on non-zero true effects
    nz = np.abs(y_true) > 1e-12
    sign_acc = float(np.mean(np.sign(y_true[nz]) == np.sign(yp[nz]))) if np.any(nz) else 1.0

    # Top-k harmful-edge identification (episode-level mean predicted vs mean true)
    tmp = df[["episode_idx", "edge"]].copy()
    tmp["yt"] = y_true
    tmp["yp"] = yp
    edge_mean = tmp.groupby("edge", as_index=False)[["yt", "yp"]].mean()
    k = min(top_k, len(edge_mean))
    true_top = set(edge_mean.nlargest(k, "yt")["edge"])
    pred_top = set(edge_mean.nlargest(k, "yp")["edge"])
    hit = len(true_top & pred_top)
    prec = hit / max(1, len(pred_top))
    rec = hit / max(1, len(true_top))

    # Empirical 90% prediction-interval coverage using validation residual quantile
    pi90_cov = float(np.mean(np.abs(err) <= resid_q90)) if y_true.size > 0 else 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "spearman_rho": rho,
        "sign_accuracy": sign_acc,
        "top2_precision": float(prec),
        "top2_recall": float(rec),
        "pi90_coverage": pi90_cov,
    }
