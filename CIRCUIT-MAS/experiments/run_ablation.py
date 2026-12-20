"""Ablation study isolating provenance, dependence, graph features, and budget control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from controller.baselines import NoInterventionController
from controller.optimization_controller import BudgetedOptimizationController
from experiments.evaluate import summarize_episodes
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.propagation_engine import PropagationEngine
from utils.config import load_config


def run_ablation(config_path: str | Path, output_dir: str | Path | None = None) -> dict:
    cfg = load_config(config_path)
    engine = PropagationEngine(cfg)
    seed = int(cfg["seed"])
    num_episodes = int(cfg["num_episodes"])
    train_seed = int(cfg.get("train_seed", seed + 5000))
    num_train = int(cfg.get("num_train_episodes", 200))
    costs = cfg.get("intervention_costs", {})
    lam = float(cfg.get("lambda_cost", 0.20))
    max_budget = float(cfg.get("max_budget_per_episode", 1.8))
    cvar_alpha = float(cfg.get("cvar_alpha", 0.90))
    v_det = float(cfg.get("verifier_detection_prob", 0.80))
    source_vocab = tuple(sorted(cfg["source_family_error_probs"].keys()))

    # Collect training logs on disjoint seeds
    base_ctrl = NoInterventionController()
    train_logs = []
    for i in range(num_train):
        train_logs.extend(engine.run_episode(base_ctrl, seed=train_seed, episode_idx=i).step_logs)

    variants = [
        ("full_circuit_mas", True, True, True, True),
        ("no_provenance", False, True, True, True),
        ("no_dependence_blend", True, False, True, True),
        ("no_graph_features", True, True, False, True),
        ("no_budget_shadow_price", True, True, True, False),
    ]

    summaries = {}
    for name, use_prov, use_dep, use_graph, use_shadow in variants:
        est = DependenceAwareRiskEstimator(use_provenance=use_prov, use_dependence=use_dep)
        est.fit_from_logs(train_logs)
        gmodel = GraphRiskModel(
            source_vocab=source_vocab,
            use_provenance=use_prov,
            use_graph_features=use_graph,
        )
        gmodel.fit_from_logs(train_logs)
        ctrl = BudgetedOptimizationController(
            risk_estimator=est,
            graph_model=gmodel,
            intervention_costs=costs,
            max_budget=max_budget,
            base_lambda=lam,
            use_dependence_blend=use_dep,
            use_budget_shadow_price=use_shadow,
            verifier_detection_prob=v_det,
        )
        res = [engine.run_episode(ctrl, seed=seed, episode_idx=i) for i in range(num_episodes)]
        summaries[name] = summarize_episodes(res, cvar_alpha=cvar_alpha)

    report = {"experiment": "ablation_study", "seed": seed, "num_episodes": num_episodes, "variants": summaries}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "ablation_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        rows = [
            {
                "variant": name,
                "harmful_rate_mean": s["harmful_action_rate"]["mean"],
                "omission_rate_mean": s["omission_rate"]["mean"],
                "task_accuracy_mean": s["task_accuracy"]["mean"],
                "total_loss_mean": s["total_decision_loss"]["mean"],
                "loss_cvar": s["decision_loss_cvar"],
                "cost_mean": s["intervention_cost"]["mean"],
                "precision": s["intervention_precision"],
                "recall_msg": s["intervention_recall_message"],
                "recall_claim": s["intervention_recall_claim"],
            }
            for name, s in summaries.items()
        ]
        pd.DataFrame(rows).to_csv(out / "ablation_summary.csv", index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CIRCUIT-MAS ablation study.")
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--output-dir", default="results/v2_corrected")
    args = parser.parse_args()
    report = run_ablation(args.config, args.output_dir)
    print("=== Ablation Study ===")
    for name, s in report["variants"].items():
        print(
            f"{name:24s} | harm={s['harmful_action_rate']['mean']:.4f} "
            f"| omit={s['omission_rate']['mean']:.4f} "
            f"| acc={s['task_accuracy']['mean']:.4f} "
            f"| loss={s['total_decision_loss']['mean']:.4f} "
            f"| cost={s['intervention_cost']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
