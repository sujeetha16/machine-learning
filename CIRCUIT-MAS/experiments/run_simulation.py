"""Experiment 001: Controlled Error Propagation Intervention (paired seeds)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from controller.baselines import NoInterventionController, TargetedEdgeBlockController
from experiments.evaluate import paired_difference_test, summarize_episodes
from simulator.propagation_engine import PropagationEngine
from utils.config import load_config


def run_experiment_001(config_path: str | Path, output_dir: str | Path | None = None) -> dict:
    """Run Scenario A (no intervention) vs. Scenario B (targeted block) on paired seeds."""
    cfg = load_config(config_path)
    engine = PropagationEngine(cfg)

    seed = int(cfg["seed"])
    num_episodes = int(cfg["num_episodes"])
    target_edge = tuple(cfg.get("target_block_edge", ["researcher_a", "analyst"]))
    block_cost = float(cfg.get("intervention_costs", {}).get("block", 0.15))
    cvar_alpha = float(cfg.get("cvar_alpha", 0.90))

    ctrl_a = NoInterventionController()
    ctrl_b = TargetedEdgeBlockController(target_edge=target_edge, block_cost=block_cost)

    results_a = [
        engine.run_episode(ctrl_a, seed=seed, episode_idx=i, inject_incorrect_override=True)
        for i in range(num_episodes)
    ]
    results_b = [
        engine.run_episode(ctrl_b, seed=seed, episode_idx=i, inject_incorrect_override=True)
        for i in range(num_episodes)
    ]

    summary_a = summarize_episodes(results_a, cvar_alpha=cvar_alpha)
    summary_b = summarize_episodes(results_b, cvar_alpha=cvar_alpha)

    paired_harmful = paired_difference_test(
        [r.harmful_action_rate for r in results_a],
        [r.harmful_action_rate for r in results_b],
    )
    paired_prop = paired_difference_test(
        [r.error_propagation_rate for r in results_a],
        [r.error_propagation_rate for r in results_b],
    )
    paired_exec = paired_difference_test(
        [float(r.incorrect_claims_reaching_executor) for r in results_a],
        [float(r.incorrect_claims_reaching_executor) for r in results_b],
    )

    report = {
        "experiment": cfg.get("experiment_name", "exp001"),
        "seed": seed,
        "num_episodes": num_episodes,
        "target_block_edge": list(target_edge),
        "scenario_a_no_intervention": summary_a,
        "scenario_b_targeted_block": summary_b,
        "paired_delta_a_minus_b": {
            "harmful_action_rate": paired_harmful,
            "error_propagation_rate": paired_prop,
            "incorrect_claims_reaching_executor": paired_exec,
        },
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "exp001_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

        rows = [
            {
                "scenario": "A_no_intervention",
                "harmful_action_rate_mean": summary_a["harmful_action_rate"]["mean"],
                "harmful_action_rate_std": summary_a["harmful_action_rate"]["std"],
                "error_propagation_rate_mean": summary_a["error_propagation_rate"]["mean"],
                "task_accuracy_mean": summary_a["task_accuracy"]["mean"],
                "intervention_cost_mean": summary_a["intervention_cost"]["mean"],
                "communication_overhead_mean": summary_a["communication_overhead"]["mean"],
                "false_intervention_rate_mean": summary_a["false_intervention_rate"]["mean"],
                "incorrect_to_executor_mean": summary_a["incorrect_claims_reaching_executor"]["mean"],
            },
            {
                "scenario": "B_targeted_block",
                "harmful_action_rate_mean": summary_b["harmful_action_rate"]["mean"],
                "harmful_action_rate_std": summary_b["harmful_action_rate"]["std"],
                "error_propagation_rate_mean": summary_b["error_propagation_rate"]["mean"],
                "task_accuracy_mean": summary_b["task_accuracy"]["mean"],
                "intervention_cost_mean": summary_b["intervention_cost"]["mean"],
                "communication_overhead_mean": summary_b["communication_overhead"]["mean"],
                "false_intervention_rate_mean": summary_b["false_intervention_rate"]["mean"],
                "incorrect_to_executor_mean": summary_b["incorrect_claims_reaching_executor"]["mean"],
            },
        ]
        pd.DataFrame(rows).to_csv(out / "exp001_summary.csv", index=False)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CIRCUIT-MAS Experiment 001.")
    parser.add_argument(
        "--config",
        default="configs/exp001_single_injection.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write JSON and CSV outputs.",
    )
    args = parser.parse_args()
    report = run_experiment_001(args.config, args.output_dir)
    a = report["scenario_a_no_intervention"]
    b = report["scenario_b_targeted_block"]
    d = report["paired_delta_a_minus_b"]["harmful_action_rate"]
    print("=== Experiment 001: Controlled Error Propagation Intervention ===")
    print(f"Episodes: {report['num_episodes']} | Seed: {report['seed']} | Blocked Edge: {report['target_block_edge']}")
    print(
        f"Scenario A (No Intervention) -> harmful={a['harmful_action_rate']['mean']:.4f}, "
        f"prop={a['error_propagation_rate']['mean']:.4f}, "
        f"inc_exec={a['incorrect_claims_reaching_executor']['mean']:.3f}, "
        f"acc={a['task_accuracy']['mean']:.4f}"
    )
    print(
        f"Scenario B (Targeted Block)  -> harmful={b['harmful_action_rate']['mean']:.4f}, "
        f"prop={b['error_propagation_rate']['mean']:.4f}, "
        f"inc_exec={b['incorrect_claims_reaching_executor']['mean']:.3f}, "
        f"acc={b['task_accuracy']['mean']:.4f}, "
        f"cost={b['intervention_cost']['mean']:.3f}, "
        f"false_int={b['false_intervention_rate']['mean']:.4f}"
    )
    print(
        f"Paired Delta (A - B) harmful_action_rate = {d['mean']:.4f} "
        f"[95% CI: {d['ci95_low']:.4f}, {d['ci95_high']:.4f}], p={d['t_pvalue']:.3e}"
    )


if __name__ == "__main__":
    main()
