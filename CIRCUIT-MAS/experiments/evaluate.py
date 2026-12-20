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
    """Aggregate episode-level results into corrected CIRCUIT-MAS evaluation metrics."""
    harmful_rates = [r.harmful_action_rate for r in results]
    omission_rates = [r.omission_rate for r in results]
    prop_rates = [r.error_propagation_rate for r in results]
    accuracies = [r.task_accuracy for r in results]
    decision_losses = [r.total_decision_loss for r in results]
    costs = [r.total_intervention_cost for r in results]
    overheads = [r.communication_overhead for r in results]
    false_int_rates = [r.false_intervention_rate for r in results]
    false_block_rates = [r.false_block_rate for r in results]
    false_verify_rates = [r.false_verification_rate for r in results]
    false_verify_drop_rates = [r.false_verify_drop_rate for r in results]
    inc_exec = [float(r.incorrect_claims_reaching_executor) for r in results]

    total_true_int = sum(r.num_true_interventions for r in results)
    total_false_int = sum(r.num_false_interventions for r in results)
    total_int = total_true_int + total_false_int
    total_incorrect_msgs = sum(r.num_incorrect_messages for r in results)

    # Consistent claim-level recall: claims with error origin that received >=1 true intervention
    total_err_claims = sum(sum(r.claim_had_error_origin.values()) for r in results)
    total_caught_err_claims = sum(
        sum(1 for cid, had in r.claim_had_error_origin.items() if had and cid in r.claims_with_true_intervention)
        for r in results
    )

    total_blocks = sum(r.num_blocks for r in results)
    total_false_blocks = sum(r.num_false_blocks for r in results)
    total_verifies = sum(r.num_verifications for r in results)
    total_false_verifies = sum(r.num_false_verifications for r in results)
    total_false_verify_drops = sum(r.num_false_verify_drops for r in results)

    all_recovery = [s for r in results for s in r.recovery_steps]

    precision = total_true_int / max(1, total_int)
    message_recall = total_true_int / max(1, total_incorrect_msgs)
    claim_recall = total_caught_err_claims / max(1, total_err_claims)

    return {
        "num_episodes": len(results),
        "harmful_action_rate": mean_std_ci95(harmful_rates),
        "omission_rate": mean_std_ci95(omission_rates),
        "error_propagation_rate": mean_std_ci95(prop_rates),
        "task_accuracy": mean_std_ci95(accuracies),
        "total_decision_loss": mean_std_ci95(decision_losses),
        "intervention_cost": mean_std_ci95(costs),
        "communication_overhead": mean_std_ci95(overheads),
        "false_intervention_rate": mean_std_ci95(false_int_rates),
        "false_block_rate": mean_std_ci95(false_block_rates),
        "false_verification_rate": mean_std_ci95(false_verify_rates),
        "false_verify_drop_rate": mean_std_ci95(false_verify_drop_rates),
        "incorrect_claims_reaching_executor": mean_std_ci95(inc_exec),
        "harmful_rate_cvar": empirical_cvar(harmful_rates, alpha=cvar_alpha),
        "decision_loss_cvar": empirical_cvar(decision_losses, alpha=cvar_alpha),
        "intervention_precision": float(precision),
        "intervention_recall_message": float(message_recall),
        "intervention_recall_claim": float(claim_recall),
        "pooled_false_block_rate": float(total_false_blocks / max(1, total_blocks)),
        "pooled_false_verification_rate": float(total_false_verifies / max(1, total_verifies)),
        "pooled_false_verify_drop_rate": float(total_false_verify_drops / max(1, total_verifies)),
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
