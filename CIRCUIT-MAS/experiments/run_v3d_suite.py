"""CIRCUIT-MAS V3-D experimental suite saving strictly to CIRCUIT-MAS/results/v3/d/."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from controller.baselines import (
    FixedThresholdController,
    IndependentVerificationController,
    NoInterventionController,
    RandomBlockController,
)
from controller.dynamic_causal_controller import DynamicCausalController
from controller.greedy_controller import GreedyRiskAwareController
from controller.optimization_controller import BudgetedOptimizationController
from experiments.evaluate import empirical_cvar, holm_bonferroni, paired_difference_test, summarize_episodes
from experiments.generate_causal_dataset import V3_SCENARIO_CONFIGS, generate_scenario_split_df
from models.graph_model import GraphRiskModel
from models.interaction_causal_estimators import StructuralOODDetector, V3C2CausalEstimator
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.propagation_engine import PropagationEngine
from utils.config import load_config


def run_v3d_suite(
    output_dir: str = "results/v3/d",
    num_train_ep_causal: int = 50,
    num_val_ep_causal: int = 25,
    num_val_ep_ctrl: int = 60,
    num_test_ep: int = 120,
    train_seed: int = 7001,
    val_seed: int = 9001,
    test_seed: int = 1001,
) -> dict:
    t0 = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Fit V3-C.2 interaction_ridge & StructuralOODDetector strictly on LOO train/val seeds
    loo_scens = tuple(s for s in V3_SCENARIO_CONFIGS if s != "combined_shift")
    tr_loo = pd.concat(
        [generate_scenario_split_df(V3_SCENARIO_CONFIGS[s], train_seed, num_train_ep_causal, "train", s) for s in loo_scens],
        ignore_index=True,
    )
    va_loo = pd.concat(
        [generate_scenario_split_df(V3_SCENARIO_CONFIGS[s], val_seed, num_val_ep_causal, "val", s) for s in loo_scens],
        ignore_index=True,
    )
    causal_est = V3C2CausalEstimator("interaction_ridge")
    causal_est.fit(tr_loo, va_loo)

    in_dist_tr = tr_loo[tr_loo["scenario"] == "in_distribution"]
    ood_det = StructuralOODDetector()
    ood_det.fit(in_dist_tr)

    # 2. Fit V2 estimators strictly on disjoint train_seed (in_distribution)
    base_cfg = load_config(V3_SCENARIO_CONFIGS["in_distribution"])
    base_eng = PropagationEngine(base_cfg)
    v2_logs = []
    for i in range(120):
        v2_logs.extend(base_eng.run_episode(NoInterventionController(), seed=train_seed, episode_idx=i).step_logs)
    source_vocab = tuple(sorted(base_cfg["source_family_error_probs"].keys()))
    indep_est = DependenceAwareRiskEstimator(use_provenance=False, use_dependence=False)
    indep_est.fit_from_logs(v2_logs)
    dep_est = DependenceAwareRiskEstimator(use_provenance=True, use_dependence=True)
    dep_est.fit_from_logs(v2_logs)
    gmodel = GraphRiskModel(source_vocab=source_vocab, use_provenance=True, use_graph_features=True)
    gmodel.fit_from_logs(v2_logs)

    costs = base_cfg["intervention_costs"]
    max_budget = float(base_cfg["max_budget_per_episode"])
    lam_o = float(base_cfg.get("omission_cost_weight", 0.5))
    v_det = float(base_cfg.get("verifier_detection_prob", 0.80))
    v_fp = float(base_cfg.get("verifier_false_positive_prob", 0.08))

    # 3. Calibrate V3-D lambda_cost strictly on disjoint val_seed (NOT test_seed!)
    val_candidates = [0.05, 0.15, 0.30, 0.60]
    best_lam = 0.20
    best_val_loss = float("inf")
    val_curve = []
    for cand in val_candidates:
        c_val = DynamicCausalController(
            causal_estimator=causal_est,
            ood_detector=ood_det,
            intervention_costs=costs,
            source_vocab=source_vocab,
            lambda_cost=cand,
        )
        losses = [base_eng.run_episode(c_val, seed=val_seed, episode_idx=i).total_decision_loss for i in range(num_val_ep_ctrl)]
        ml = float(np.mean(losses))
        val_curve.append({"lambda_cost": cand, "val_mean_total_loss": ml})
        if ml < best_val_loss:
            best_val_loss = ml
            best_lam = cand

    # 4. Evaluate 7 controllers across all 6 shift scenarios on identical paired seeds
    bench_rows = []
    paired_vs_v2: dict[str, dict] = {}
    raw_p_vs_v2: dict[str, float] = {}

    for scen, cfg_path in V3_SCENARIO_CONFIGS.items():
        cfg = load_config(cfg_path)
        eng = PropagationEngine(cfg)
        controllers = {
            "no_intervention": NoInterventionController(),
            "random_blocking": RandomBlockController(block_prob=0.20, block_cost=float(costs["block"])),
            "fixed_threshold": FixedThresholdController(estimator=indep_est, threshold=0.35, block_cost=float(costs["block"])),
            "independent_verification": IndependentVerificationController(verify_cost=float(costs["verify"])),
            "v2_greedy_risk_aware": GreedyRiskAwareController(
                risk_estimator=dep_est,
                intervention_costs=costs,
                lambda_cost=0.60,
                lambda_omission=lam_o,
                verifier_detection_prob=v_det,
                verifier_false_positive_prob=v_fp,
            ),
            "v2_circuit_mas_full": BudgetedOptimizationController(
                risk_estimator=dep_est,
                graph_model=gmodel,
                intervention_costs=costs,
                max_budget=max_budget,
                base_lambda=0.60,
                lambda_omission=lam_o,
                verifier_detection_prob=v_det,
                verifier_false_positive_prob=v_fp,
            ),
            "v3d_dynamic_causal": DynamicCausalController(
                causal_estimator=causal_est,
                ood_detector=ood_det,
                intervention_costs=costs,
                source_vocab=source_vocab,
                lambda_cost=best_lam,
            ),
        }
        scen_results = {}
        for cname, ctrl in controllers.items():
            ep_res = [eng.run_episode(ctrl, seed=test_seed, episode_idx=i) for i in range(num_test_ep)]
            scen_results[cname] = ep_res
            s = summarize_episodes(ep_res, cvar_alpha=0.90)
            losses_arr = [r.total_decision_loss for r in ep_res]
            bench_rows.append(
                {
                    "scenario": scen,
                    "controller": cname,
                    "mean_total_loss": s["total_decision_loss"]["mean"],
                    "loss_ci95_low": s["total_decision_loss"]["ci95_low"],
                    "loss_ci95_high": s["total_decision_loss"]["ci95_high"],
                    "cvar_90": empirical_cvar(losses_arr, alpha=0.90),
                    "cvar_95": empirical_cvar(losses_arr, alpha=0.95),
                    "harmful_rate": s["harmful_action_rate"]["mean"],
                    "omission_rate": s["omission_rate"]["mean"],
                    "task_accuracy": s["task_accuracy"]["mean"],
                    "intervention_cost": s["intervention_cost"]["mean"],
                    "overhead": s["communication_overhead"]["mean"],
                    "false_block_rate": s["pooled_false_block_rate"],
                }
            )
        # Paired test: v2_circuit_mas_full - v3d_dynamic_causal (positive = V3-D lower loss!)
        t = paired_difference_test(
            [r.total_decision_loss for r in scen_results["v2_circuit_mas_full"]],
            [r.total_decision_loss for r in scen_results["v3d_dynamic_causal"]],
        )
        paired_vs_v2[scen] = t
        raw_p_vs_v2[scen] = t["t_pvalue"]

    adj_p = holm_bonferroni(raw_p_vs_v2)
    for scen in paired_vs_v2:
        paired_vs_v2[scen]["holm_pvalue"] = adj_p[scen]

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out / "v3d_benchmark.csv", index=False)

    # 5. V3-D 5-variant ablation across all 6 scenarios
    abl_rows = []
    abl_variants = [
        ("full_v3d", True, True, True),
        ("no_cost_aware", False, True, True),
        ("no_ewma", True, False, True),
        ("no_structural_ood", True, True, False),
        ("no_detectors", True, False, False),
    ]
    for scen, cfg_path in V3_SCENARIO_CONFIGS.items():
        eng = PropagationEngine(load_config(cfg_path))
        for vname, u_cost, u_ewma, u_ood in abl_variants:
            ctrl = DynamicCausalController(
                causal_estimator=causal_est,
                ood_detector=ood_det,
                intervention_costs=costs,
                source_vocab=source_vocab,
                lambda_cost=best_lam,
                use_cost_aware=u_cost,
                use_ewma=u_ewma,
                use_structural_ood=u_ood,
            )
            ep_res = [eng.run_episode(ctrl, seed=test_seed, episode_idx=i) for i in range(num_test_ep)]
            s = summarize_episodes(ep_res, cvar_alpha=0.90)
            losses_arr = [r.total_decision_loss for r in ep_res]
            abl_rows.append(
                {
                    "scenario": scen,
                    "variant": vname,
                    "mean_total_loss": s["total_decision_loss"]["mean"],
                    "cvar_90": empirical_cvar(losses_arr, alpha=0.90),
                    "cvar_95": empirical_cvar(losses_arr, alpha=0.95),
                    "task_accuracy": s["task_accuracy"]["mean"],
                    "intervention_cost": s["intervention_cost"]["mean"],
                }
            )
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(out / "v3d_ablation.csv", index=False)

    manifest = {
        "train_seed": train_seed,
        "val_seed": val_seed,
        "test_seed": test_seed,
        "num_test_episodes_per_scenario": num_test_ep,
        "calibrated_lambda_cost": best_lam,
        "validation_lambda_curve": val_curve,
        "paired_v2_minus_v3d_total_loss": paired_vs_v2,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    with (out / "v3d_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return {"manifest": manifest, "bench_df": bench_df, "abl_df": abl_df}


if __name__ == "__main__":
    res = run_v3d_suite()
    print(f"Calibrated val lambda_cost = {res['manifest']['calibrated_lambda_cost']}")
    print("\n=== Mean Across All 6 Scenarios ===")
    b = res["bench_df"].groupby("controller")[["mean_total_loss", "cvar_90", "cvar_95", "task_accuracy", "intervention_cost", "false_block_rate"]].mean()
    print(b.round(4).to_string())
    print("\n=== Ablation Mean Across All 6 Scenarios ===")
    a = res["abl_df"].groupby("variant")[["mean_total_loss", "cvar_90", "cvar_95", "task_accuracy", "intervention_cost"]].mean()
    print(a.round(4).to_string())
    print(f"\nRuntime: {res['manifest']['runtime_seconds']}s")
