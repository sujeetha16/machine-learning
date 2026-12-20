"""Quantitative evaluation metrics, confidence intervals, CVaR, and paired statistical tests."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats

from simulator.types import EpisodeResult


def mean_std_ci95(values: list[float] | np.ndarray) -> dict[str, float]:
    """Compute sample mean, standard deviation, and 95% normal-approx CI."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / np.sqrt(max(1, n))
    half = 1.96 * se
    return {
        "mean": mean,
        "std": std,
        "ci95_low": float(mean - half),
        "ci95_high": float(mean + half),
    }


def empirical_cvar(values: list[float] | np.ndarray, alpha: float = 0.90) -> float:
    """Compute empirical Conditional Value at Risk (tail mean above alpha quantile)."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    q = float(np.quantile(arr, alpha))
    tail = arr[arr >= q]
    if tail.size == 0:
        return q
    return float(np.mean(tail))


def summarize_episodes(
    results: list[EpisodeResult],
    cvar_alpha: float = 0.90,
) -> dict[str, Any]:
    """Aggregate episode-level results into required CIRCUIT-MAS evaluation metrics."""
    harmful_rates = [r.harmful_action_rate for r in results]
    prop_rates = [r.error_propagation_rate for r in results]
    accuracies = [r.task_accuracy for r in results]
    costs = [r.total_intervention_cost for r in results]
    overheads = [r.communication_overhead for r in results]
    false_int_rates = [r.false_intervention_rate for r in results]
    inc_exec = [float(r.incorrect_claims_reaching_executor) for r in results]

    total_true_int = sum(r.num_true_interventions for r in results)
    total_false_int = sum(r.num_false_interventions for r in results)
    total_int = total_true_int + total_false_int
    total_err_origin = sum(sum(r.claim_had_error_origin.values()) for r in results)
    all_recovery = [s for r in results for s in r.recovery_steps]

    precision = total_true_int / max(1, total_int)
    recall = total_true_int / max(1, total_err_origin)

    return {
        "num_episodes": len(results),
        "harmful_action_rate": mean_std_ci95(harmful_rates),
        "error_propagation_rate": mean_std_ci95(prop_rates),
        "task_accuracy": mean_std_ci95(accuracies),
        "intervention_cost": mean_std_ci95(costs),
        "communication_overhead": mean_std_ci95(overheads),
        "false_intervention_rate": mean_std_ci95(false_int_rates),
        "incorrect_claims_reaching_executor": mean_std_ci95(inc_exec),
        "harmful_rate_cvar": empirical_cvar(harmful_rates, alpha=cvar_alpha),
        "intervention_precision": float(precision),
        "intervention_recall": float(recall),
        "mean_recovery_steps": float(np.mean(all_recovery)) if all_recovery else 0.0,
    }


def paired_difference_test(
    values_a: list[float] | np.ndarray,
    values_b: list[float] | np.ndarray,
) -> dict[str, float]:
    """Compare paired episode metrics (A - B) via paired t-test and Wilcoxon signed-rank."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    diff = a - b
    stats_dict = mean_std_ci95(diff)
    if diff.size < 2 or np.allclose(diff, 0.0):
        return {**stats_dict, "t_stat": 0.0, "t_pvalue": 1.0, "wilcoxon_pvalue": 1.0}
    t_res = stats.ttest_rel(a, b)
    try:
        w_res = stats.wilcoxon(diff)
        w_p = float(w_res.pvalue)
    except ValueError:
        w_p = 1.0
    return {
        **stats_dict,
        "t_stat": float(t_res.statistic),
        "t_pvalue": float(t_res.pvalue),
        "wilcoxon_pvalue": w_p,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down adjustment for multiple comparisons."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = float(running_max)
    return adjusted
