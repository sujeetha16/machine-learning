"""Benchmark all 7 controllers on paired seeds using disjointly trained risk models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from controller.baselines import (
    FixedThresholdController,
    IndependentVerificationController,
    MajorityVoteController,
    NoInterventionController,
    RandomBlockController,
)
from controller.greedy_controller import GreedyRiskAwareController
from controller.optimization_controller import BudgetedOptimizationController
from experiments.evaluate import holm_bonferroni, paired_difference_test, summarize_episodes
from models.calibration import brier_score, expected_calibration_error
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation, VerificationStatus
from utils.config import load_config


def _collect_training_logs(engine: PropagationEngine, train_seed: int, num_train: int):
    ctrl = NoInterventionController()
    logs = []
    for i in range(num_train):
        res = engine.run_episode(ctrl, seed=train_seed, episode_idx=i)
        logs.extend(res.step_logs)
    return logs


def _eval_calibration(
    logs,
    estimator: DependenceAwareRiskEstimator,
    graph_model: GraphRiskModel,
) -> dict[str, dict[str, float]]:
    y_true = np.array([0.0 if r.is_correct else 1.0 for r in logs], dtype=float)
    p_dep = []
    p_graph = []
    for r in logs:
        obs = AgentObservation(
            message_id=r.message_id,
            claim_id=r.claim_id,
            sender_id=r.sender_id,
            receiver_id=r.receiver_id,
            source_id=r.source_id,
            parent_message_id=r.parent_message_id,
            step=r.step,
            verification_status=VerificationStatus.UNVERIFIED,
            ancestry_depth=r.ancestry_depth,
            shared_source_agent_count=r.shared_source_agent_count,
            same_claim_agreeing_messages=r.same_claim_agreeing_messages,
            distinct_sources_for_claim=r.distinct_sources_for_claim,
            path_risk_degree=r.path_risk_degree,
        )
        p_dep.append(estimator.predict_error_prob(obs))
        p_graph.append(graph_model.predict_error_prob(obs))

    p_dep_arr = np.asarray(p_dep, dtype=float)
    p_graph_arr = np.asarray(p_graph, dtype=float)
    return {
        "dependence_estimator": {
            "brier": brier_score(y_true, p_dep_arr),
            "ece": expected_calibration_error(y_true, p_dep_arr),
        },
        "graph_risk_model": {
            "brier": brier_score(y_true, p_graph_arr),
            "ece": expected_calibration_error(y_true, p_graph_arr),
        },
    }


def run_baselines(config_path: str | Path, output_dir: str | Path | None = None) -> dict:
    cfg = load_config(config_path)
    engine = PropagationEngine(cfg)
    seed = int(cfg["seed"])
    num_episodes = int(cfg["num_episodes"])
    train_seed = int(cfg.get("train_seed", seed + 5000))
    num_train = int(cfg.get("num_train_episodes", 200))
    costs = cfg.get("intervention_costs", {})
    cvar_alpha = float(cfg.get("cvar_alpha", 0.90))
    lam = float(cfg.get("lambda_cost", 0.20))
    lam_o = float(cfg.get("omission_cost_weight", 0.50))
    max_budget = float(cfg.get("max_budget_per_episode", 1.8))
    v_det = float(cfg.get("verifier_detection_prob", 0.80))
    v_fp = float(cfg.get("verifier_false_positive_prob", 0.08))
    val_seed = int(cfg.get("val_seed", seed + 9000))
    num_val = int(cfg.get("num_val_episodes", 120))

    # 1. Fit models strictly on disjoint training seeds
    train_logs = _collect_training_logs(engine, train_seed, num_train)
    source_vocab = tuple(sorted(cfg["source_family_error_probs"].keys()))

    indep_est = DependenceAwareRiskEstimator(use_provenance=False, use_dependence=False)
    indep_est.fit_from_logs(train_logs)

    dep_est = DependenceAwareRiskEstimator(use_provenance=True, use_dependence=True)
    dep_est.fit_from_logs(train_logs)

    graph_model = GraphRiskModel(
        source_vocab=source_vocab,
        use_provenance=True,
        use_graph_features=True,
    )
    graph_model.fit_from_logs(train_logs)

    # 1b. Calibrate base_lambda strictly on disjoint validation episodes (train/val/test split)
    candidate_lambdas = [0.05, 0.15, 0.30, 0.60]
    best_val_lam = lam
    best_val_loss = float("inf")
    for cand_lam in candidate_lambdas:
        val_ctrl = BudgetedOptimizationController(
            risk_estimator=dep_est,
            graph_model=graph_model,
            intervention_costs=costs,
            max_budget=max_budget,
            base_lambda=cand_lam,
            lambda_omission=lam_o,
            verifier_detection_prob=v_det,
            verifier_false_positive_prob=v_fp,
        )
        val_losses = [
            engine.run_episode(val_ctrl, seed=val_seed, episode_idx=i).total_decision_loss
            for i in range(num_val)
        ]
        mean_val = float(np.mean(val_losses))
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_val_lam = cand_lam

    # 2. Construct the 7 benchmark controllers
    controllers = {
        "no_intervention": NoInterventionController(),
        "random_blocking": RandomBlockController(
            block_prob=float(cfg.get("random_block_prob", 0.20)),
            block_cost=float(costs.get("block", 0.15)),
        ),
        "fixed_threshold": FixedThresholdController(
            estimator=indep_est,
            threshold=float(cfg.get("fixed_risk_threshold", 0.30)),
            block_cost=float(costs.get("block", 0.15)),
        ),
        "majority_voting": MajorityVoteController(block_cost=float(costs.get("block", 0.15))),
        "independent_verification": IndependentVerificationController(
            verify_cost=float(costs.get("verify", 0.30)),
        ),
        "greedy_risk_aware": GreedyRiskAwareController(
            risk_estimator=dep_est,
            intervention_costs=costs,
            lambda_cost=best_val_lam,
            lambda_omission=lam_o,
            use_causal_weighting=True,
            verifier_detection_prob=v_det,
            verifier_false_positive_prob=v_fp,
        ),
        "circuit_mas_full": BudgetedOptimizationController(
            risk_estimator=dep_est,
            graph_model=graph_model,
            intervention_costs=costs,
            max_budget=max_budget,
            base_lambda=best_val_lam,
            lambda_omission=lam_o,
            use_dependence_blend=True,
            use_budget_shadow_price=True,
            verifier_detection_prob=v_det,
            verifier_false_positive_prob=v_fp,
        ),
    }

    # 3. Evaluate on identical paired test episodes
    all_results = {}
    summaries = {}
    for name, ctrl in controllers.items():
        res_list = [
            engine.run_episode(ctrl, seed=seed, episode_idx=i)
            for i in range(num_episodes)
        ]
        all_results[name] = res_list
        summaries[name] = summarize_episodes(res_list, cvar_alpha=cvar_alpha)

    # Calibration on held-out no-intervention test logs
    test_logs = [log for r in all_results["no_intervention"] for log in r.step_logs]
    calibration = _eval_calibration(test_logs, dep_est, graph_model)

    # Paired tests on total_decision_loss vs. no_intervention with Holm-Bonferroni correction
    base_loss = [r.total_decision_loss for r in all_results["no_intervention"]]
    raw_p = {}
    paired_tests = {}
    for name in controllers:
        if name == "no_intervention":
            continue
        t = paired_difference_test(base_loss, [r.total_decision_loss for r in all_results[name]])
        paired_tests[name] = t
        raw_p[name] = t["t_pvalue"]
    adj_p = holm_bonferroni(raw_p)
    for name in paired_tests:
        paired_tests[name]["holm_pvalue"] = adj_p[name]

    report = {
        "experiment": cfg.get("experiment_name", "baselines"),
        "seed": seed,
        "train_seed": train_seed,
        "val_seed": val_seed,
        "calibrated_lambda_cost": best_val_lam,
        "omission_cost_weight": lam_o,
        "num_episodes": num_episodes,
        "calibration": calibration,
        "summaries": summaries,
        "paired_loss_vs_no_intervention": paired_tests,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "baselines_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        rows = []
        for name, s in summaries.items():
            rows.append(
                {
                    "controller": name,
                    "harmful_rate_mean": s["harmful_action_rate"]["mean"],
                    "omission_rate_mean": s["omission_rate"]["mean"],
                    "task_accuracy_mean": s["task_accuracy"]["mean"],
                    "total_loss_mean": s["total_decision_loss"]["mean"],
                    "loss_cvar": s["decision_loss_cvar"],
                    "propagation_rate_mean": s["error_propagation_rate"]["mean"],
                    "cost_mean": s["intervention_cost"]["mean"],
                    "false_block_rate": s["pooled_false_block_rate"],
                    "false_verify_rate": s["pooled_false_verification_rate"],
                    "recall_msg": s["intervention_recall_message"],
                    "recall_claim": s["intervention_recall_claim"],
                    "holm_p_loss_vs_none": adj_p.get(name, 1.0),
                }
            )
        pd.DataFrame(rows).to_csv(out / "baselines_summary.csv", index=False)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CIRCUIT-MAS baseline benchmark.")
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--output-dir", default="results/v2_corrected")
    args = parser.parse_args()
    report = run_baselines(args.config, args.output_dir)
    print(f"=== Corrected Baseline Benchmark (val lambda_cost={report['calibrated_lambda_cost']}, lambda_o={report['omission_cost_weight']}) ===")
    for name, s in report["summaries"].items():
        print(
            f"{name:25s} | harm={s['harmful_action_rate']['mean']:.4f} "
            f"| omit={s['omission_rate']['mean']:.4f} "
            f"| acc={s['task_accuracy']['mean']:.4f} "
            f"| loss={s['total_decision_loss']['mean']:.4f} "
            f"| cost={s['intervention_cost']['mean']:.3f} "
            f"| f_blk={s['pooled_false_block_rate']:.3f}"
        )
    cal = report["calibration"]
    print(
        f"\nCalibration (test no-intervention logs) -> "
        f"dep_est: Brier={cal['dependence_estimator']['brier']:.4f}, ECE={cal['dependence_estimator']['ece']:.4f} | "
        f"graph_model: Brier={cal['graph_risk_model']['brier']:.4f}, ECE={cal['graph_risk_model']['ece']:.4f}"
    )


if __name__ == "__main__":
    main()
