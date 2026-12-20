"""Phase D suite: vectorization benchmark, Pareto sweep, equal-budget check, and paired Delta_e."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from controller.baselines import NoInterventionController, TargetedEdgeBlockController
from controller.optimization_controller import BudgetedOptimizationController
from experiments.evaluate import summarize_episodes
from models.graph_model import GraphRiskModel
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.graph_generator import BASE_EDGES
from simulator.propagation_engine import PropagationEngine
from simulator.types import AgentObservation, VerificationStatus
from utils.config import load_config


def run_suite(config_path: str = "configs/baselines.yaml", output_dir: str = "results/v2_corrected") -> dict:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    engine = PropagationEngine(cfg)
    seed = int(cfg["seed"])
    train_seed = int(cfg.get("train_seed", 7001))
    costs = cfg["intervention_costs"]
    source_vocab = tuple(sorted(cfg["source_family_error_probs"].keys()))

    # Collect training logs on disjoint seeds
    base_ctrl = NoInterventionController()
    train_logs = []
    for i in range(150):
        train_logs.extend(engine.run_episode(base_ctrl, seed=train_seed, episode_idx=i).step_logs)

    dep_est = DependenceAwareRiskEstimator(use_provenance=True, use_dependence=True)
    dep_est.fit_from_logs(train_logs)
    gmodel = GraphRiskModel(source_vocab=source_vocab, use_provenance=True, use_graph_features=True)
    gmodel.fit_from_logs(train_logs)

    # 1. Inference speed benchmark (sklearn reference vs. scalar-folded)
    obs_list = [
        AgentObservation(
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
        for r in train_logs[:2000]
    ]
    t0 = time.perf_counter()
    p_ref = [gmodel.predict_error_prob_sklearn(o) for o in obs_list]
    t_sklearn = time.perf_counter() - t0
    t1 = time.perf_counter()
    p_fast = [gmodel.predict_error_prob(o) for o in obs_list]
    t_fast = time.perf_counter() - t1
    max_abs_diff = float(np.max(np.abs(np.array(p_ref) - np.array(p_fast))))
    bench = {
        "n_samples": len(obs_list),
        "sklearn_seconds": round(t_sklearn, 6),
        "folded_seconds": round(t_fast, 6),
        "speedup_factor": round(t_sklearn / max(1e-9, t_fast), 2),
        "max_abs_diff": max_abs_diff,
    }

    # 2. Pareto sweep over lambda_omission x lambda_cost
    pareto_rows = []
    for lam_o in (0.25, 0.50, 1.00):
        for lam_c in (0.05, 0.20, 0.50):
            ctrl = BudgetedOptimizationController(
                risk_estimator=dep_est,
                graph_model=gmodel,
                intervention_costs=costs,
                max_budget=float(cfg.get("max_budget_per_episode", 1.8)),
                base_lambda=lam_c,
                lambda_omission=lam_o,
                verifier_detection_prob=float(cfg.get("verifier_detection_prob", 0.80)),
                verifier_false_positive_prob=float(cfg.get("verifier_false_positive_prob", 0.08)),
            )
            res = [engine.run_episode(ctrl, seed=seed, episode_idx=i) for i in range(150)]
            s = summarize_episodes(res)
            pareto_rows.append(
                {
                    "lambda_omission": lam_o,
                    "lambda_cost": lam_c,
                    "harmful_rate": s["harmful_action_rate"]["mean"],
                    "omission_rate": s["omission_rate"]["mean"],
                    "task_accuracy": s["task_accuracy"]["mean"],
                    "total_loss": s["total_decision_loss"]["mean"],
                    "cost": s["intervention_cost"]["mean"],
                }
            )
    pd.DataFrame(pareto_rows).to_csv(out / "pareto_sweep.csv", index=False)

    # 3. Equal-budget sweep
    budget_rows = []
    for b in (0.6, 1.2, 1.8, 3.0):
        b_cfg = dict(cfg)
        b_cfg["max_budget_per_episode"] = b
        b_eng = PropagationEngine(b_cfg)
        ctrl = BudgetedOptimizationController(
            risk_estimator=dep_est,
            graph_model=gmodel,
            intervention_costs=costs,
            max_budget=b,
            base_lambda=0.15,
            lambda_omission=0.50,
            verifier_detection_prob=float(cfg.get("verifier_detection_prob", 0.80)),
            verifier_false_positive_prob=float(cfg.get("verifier_false_positive_prob", 0.08)),
        )
        res = [b_eng.run_episode(ctrl, seed=seed, episode_idx=i) for i in range(150)]
        s = summarize_episodes(res)
        budget_rows.append(
            {
                "max_budget": b,
                "harmful_rate": s["harmful_action_rate"]["mean"],
                "omission_rate": s["omission_rate"]["mean"],
                "task_accuracy": s["task_accuracy"]["mean"],
                "total_loss": s["total_decision_loss"]["mean"],
                "cost_used": s["intervention_cost"]["mean"],
            }
        )
    pd.DataFrame(budget_rows).to_csv(out / "equal_budget_sweep.csv", index=False)

    # 4. Paired counterfactual edge-level Delta_e = E[Y | allow] - E[Y | block]
    cf_rows = []
    allow_res = [engine.run_episode(NoInterventionController(), seed=seed, episode_idx=i) for i in range(200)]
    allow_harm = np.array([r.harmful_action_rate for r in allow_res], dtype=float)
    allow_loss = np.array([r.total_decision_loss for r in allow_res], dtype=float)
    for edge in BASE_EDGES:
        if edge[0] == "planner":
            continue
        blk_ctrl = TargetedEdgeBlockController(edge, block_cost=float(costs["block"]))
        blk_res = [engine.run_episode(blk_ctrl, seed=seed, episode_idx=i) for i in range(200)]
        blk_harm = np.array([r.harmful_action_rate for r in blk_res], dtype=float)
        blk_loss = np.array([r.total_decision_loss for r in blk_res], dtype=float)
        cf_rows.append(
            {
                "edge": f"{edge[0]}->{edge[1]}",
                "delta_harm_allow_minus_block": float(np.mean(allow_harm - blk_harm)),
                "delta_loss_allow_minus_block": float(np.mean(allow_loss - blk_loss)),
                "block_false_block_rate": float(np.mean([r.false_block_rate for r in blk_res])),
                "block_omission_rate": float(np.mean([r.omission_rate for r in blk_res])),
            }
        )
    pd.DataFrame(cf_rows).to_csv(out / "paired_counterfactual_edges.csv", index=False)

    summary = {
        "vectorization_benchmark": bench,
        "pareto_sweep": pareto_rows,
        "equal_budget_sweep": budget_rows,
        "paired_counterfactual_edges": cf_rows,
    }
    with (out / "phase_d_suite.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    res = run_suite()
    print("=== Vectorization Benchmark ===")
    print(res["vectorization_benchmark"])
    print("\n=== Paired Counterfactual Edges (Allow - Block) ===")
    for row in res["paired_counterfactual_edges"]:
        print(
            f"{row['edge']:26s} | d_harm={row['delta_harm_allow_minus_block']:+.4f} "
            f"| d_loss={row['delta_loss_allow_minus_block']:+.4f} "
            f"| omit={row['block_omission_rate']:.4f}"
        )
