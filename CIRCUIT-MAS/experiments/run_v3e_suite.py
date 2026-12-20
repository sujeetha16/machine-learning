"""CIRCUIT-MAS V3-E experimental suite saving strictly to CIRCUIT-MAS/results/v3/e/."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from controller.baselines import IndependentVerificationController, NoInterventionController
from controller.dynamic_causal_controller import DynamicCausalController
from controller.greedy_controller import GreedyRiskAwareController
from controller.optimization_controller import BudgetedOptimizationController
from controller.v3e_controller import (
    STEP_LOCAL_BASE_COLS,
    StepLocalInteractionEstimator,
    V3EDynamicCausalController,
)
from experiments.evaluate import empirical_cvar, holm_bonferroni, paired_difference_test, summarize_episodes
from experiments.generate_causal_dataset import V3_SCENARIO_CONFIGS, generate_scenario_split_df
from models.graph_model import GraphRiskModel
from models.interaction_causal_estimators import StructuralOODDetector, V3C2CausalEstimator
from models.risk_estimator import DependenceAwareRiskEstimator
from simulator.propagation_engine import PropagationEngine
from utils.config import load_config


def _to_step_local_df(df: pd.DataFrame) -> pd.DataFrame:
    """Project paired counterfactual rows into the exact step-local feature schema."""
    out = pd.DataFrame()
    out["edge"] = df["edge"]
    out["step"] = df["mean_step"]
    out["ancestry_depth"] = df["mean_depth"]
    out["shared_source_agent_count"] = df["mean_shared_source_agents"]
    out["same_claim_agreeing_messages"] = df["mean_agreeing_messages"]
    out["distinct_sources_for_claim"] = df["mean_distinct_sources"]
    out["path_risk_degree"] = df["mean_path_risk_degree"]
    out["receiver_is_executor"] = df["receiver_is_executor"]
    out["receiver_is_verifier"] = df["receiver_is_verifier"]
    out["sender_is_researcher_a"] = df["sender_is_researcher_a"]
    out["sender_is_researcher_b"] = df["sender_is_researcher_b"]
    out["sender_is_analyst"] = df["sender_is_analyst"]
    out["sender_is_verifier"] = df["sender_is_verifier"]
    out["src_family_0"] = df["src_frac_family_0"]
    out["src_family_1"] = df["src_frac_family_1"]
    out["src_family_2"] = df["src_frac_family_2"]
    out["is_shortcut_a_exec"] = df["shortcut_res_a_exec_exists"]
    out["is_shortcut_b_exec"] = df["shortcut_res_b_exec_exists"]
    for col in ("delta_block", "delta_verify", "delta_reroute"):
        out[col] = df[col]
    return out


def run_v3e_suite(
    output_dir: str = "results/v3/e",
    num_train_ep_causal: int = 50,
    num_val_ep_causal: int = 25,
    num_val_ep_ctrl: int = 120,
    num_test_ep: int = 150,
    train_seed: int = 7001,
    val_seed: int = 9001,
    test_seed: int = 1001,
) -> dict:
    t0 = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    loo_scens = tuple(s for s in V3_SCENARIO_CONFIGS if s != "combined_shift")
    tr_loo = pd.concat(
        [generate_scenario_split_df(V3_SCENARIO_CONFIGS[s], train_seed, num_train_ep_causal, "train", s) for s in loo_scens],
        ignore_index=True,
    )
    va_loo = pd.concat(
        [generate_scenario_split_df(V3_SCENARIO_CONFIGS[s], val_seed, num_val_ep_causal, "val", s) for s in loo_scens],
        ignore_index=True,
    )

    # Fit step-local V3-E estimator (interaction vs additive comparison)
    tr_sl = _to_step_local_df(tr_loo)
    va_sl = _to_step_local_df(va_loo)
    est_v3e = StepLocalInteractionEstimator(use_interactions=True)
    est_v3e.fit(tr_sl, va_sl)

    # Keep V3-D estimator for direct apples-to-apples comparison
    est_v3d = V3C2CausalEstimator("interaction_ridge")
    est_v3d.fit(tr_loo, va_loo)
    ood_det = StructuralOODDetector()
    ood_det.fit(tr_loo[tr_loo["scenario"] == "in_distribution"])

    # Fit V2 baselines strictly on disjoint train_seed
    base_cfg = load_config(V3_SCENARIO_CONFIGS["in_distribution"])
    base_eng = PropagationEngine(base_cfg)
    v2_logs = []
    for i in range(120):
        v2_logs.extend(base_eng.run_episode(NoInterventionController(), seed=train_seed, episode_idx=i).step_logs)
    source_vocab = tuple(sorted(base_cfg["source_family_error_probs"].keys()))
    dep_est = DependenceAwareRiskEstimator(use_provenance=True, use_dependence=True)
    dep_est.fit_from_logs(v2_logs)
    gmodel = GraphRiskModel(source_vocab=source_vocab, use_provenance=True, use_graph_features=True)
    gmodel.fit_from_logs(v2_logs)

    costs = base_cfg["intervention_costs"]
    max_budget = float(base_cfg["max_budget_per_episode"])
    lam_o = float(base_cfg.get("omission_cost_weight", 0.5))
    v_det = float(base_cfg.get("verifier_detection_prob", 0.80))
    v_fp = float(base_cfg.get("verifier_false_positive_prob", 0.08))

    # Calibrate lambda_cost & block_omission_penalty strictly on larger val_seed (NOT test_seed!)
    val_grid = [
        (0.05, 0.00),
        (0.15, 0.00),
        (0.30, 0.00),
        (0.60, 0.00),
        (1.00, 0.00),
        (0.30, 0.08),
        (0.60, 0.08),
    ]
    best_lam, best_bpen = 0.60, 0.0
    best_val_loss = float("inf")
    val_rows = []
    for lam_c, b_pen in val_grid:
        c_val = V3EDynamicCausalController(
            estimator=est_v3e,
            ood_detector=ood_det,
            intervention_costs=costs,
            lambda_cost=lam_c,
            block_omission_penalty=b_pen,
        )
        losses = [base_eng.run_episode(c_val, seed=val_seed, episode_idx=i).total_decision_loss for i in range(num_val_ep_ctrl)]
        ml = float(np.mean(losses))
        val_rows.append({"lambda_cost": lam_c, "block_omission_penalty": b_pen, "val_mean_total_loss": ml})
        if ml < best_val_loss:
            best_val_loss = ml
            best_lam, best_bpen = lam_c, b_pen
    pd.DataFrame(val_rows).to_csv(out / "v3e_val_calibration.csv", index=False)

    # Full benchmark across all 6 scenarios on identical paired seeds
    bench_rows = []
    ewma_rows = []
    paired_vs_v2: dict[str, dict] = {}
    raw_p: dict[str, float] = {}

    for scen, cfg_path in V3_SCENARIO_CONFIGS.items():
        eng = PropagationEngine(load_config(cfg_path))
        v3e_ctrl = V3EDynamicCausalController(
            estimator=est_v3e,
            ood_detector=ood_det,
            intervention_costs=costs,
            lambda_cost=best_lam,
            block_omission_penalty=best_bpen,
        )
        controllers = {
            "no_intervention": NoInterventionController(),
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
                causal_estimator=est_v3d,
                ood_detector=ood_det,
                intervention_costs=costs,
                source_vocab=source_vocab,
                lambda_cost=0.05,
            ),
            "v3e_dynamic_causal": v3e_ctrl,
        }
        scen_res = {}
        for cname, ctrl in controllers.items():
            fb_tot = 0
            dr_tot = 0
            ood_tot = 0
            ver_tot = 0
            blk_tot = 0
            rer_tot = 0
            ep_res = []
            for i in range(num_test_ep):
                r = eng.run_episode(ctrl, seed=test_seed, episode_idx=i)
                ep_res.append(r)
                if cname == "v3e_dynamic_causal":
                    fb_tot += v3e_ctrl.feedback_events
                    dr_tot += v3e_ctrl.drift_events
                    ood_tot += v3e_ctrl.ood_events
                    ver_tot += v3e_ctrl.verify_actions
                    blk_tot += v3e_ctrl.block_actions
                    rer_tot += v3e_ctrl.reroute_actions
            if cname == "v3e_dynamic_causal":
                ewma_rows.append(
                    {
                        "scenario": scen,
                        "mean_feedback_events": fb_tot / num_test_ep,
                        "mean_ewma_drift_flags": dr_tot / num_test_ep,
                        "mean_structural_ood_flags": ood_tot / num_test_ep,
                        "mean_verify_actions": ver_tot / num_test_ep,
                        "mean_block_actions": blk_tot / num_test_ep,
                        "mean_reroute_actions": rer_tot / num_test_ep,
                    }
                )
            scen_res[cname] = ep_res
            s = summarize_episodes(ep_res, cvar_alpha=0.90)
            losses_arr = [r.total_decision_loss for r in ep_res]
            bench_rows.append(
                {
                    "scenario": scen,
                    "controller": cname,
                    "mean_total_loss": s["total_decision_loss"]["mean"],
                    "cvar_90": empirical_cvar(losses_arr, alpha=0.90),
                    "cvar_95": empirical_cvar(losses_arr, alpha=0.95),
                    "task_accuracy": s["task_accuracy"]["mean"],
                    "omission_rate": s["omission_rate"]["mean"],
                    "intervention_cost": s["intervention_cost"]["mean"],
                    "false_block_rate": s["pooled_false_block_rate"],
                    "false_verify_rate": s["pooled_false_verification_rate"],
                }
            )
        t = paired_difference_test(
            [r.total_decision_loss for r in scen_res["v2_circuit_mas_full"]],
            [r.total_decision_loss for r in scen_res["v3e_dynamic_causal"]],
        )
        paired_vs_v2[scen] = t
        raw_p[scen] = t["t_pvalue"]

    adj_p = holm_bonferroni(raw_p)
    for scen in paired_vs_v2:
        paired_vs_v2[scen]["holm_pvalue"] = adj_p[scen]

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out / "v3e_benchmark.csv", index=False)
    ewma_df = pd.DataFrame(ewma_rows)
    ewma_df.to_csv(out / "v3e_detector_activity.csv", index=False)

    # 5-variant V3-E ablation
    abl_rows = []
    for scen, cfg_path in V3_SCENARIO_CONFIGS.items():
        eng = PropagationEngine(load_config(cfg_path))
        for vname, u_cost, u_ewma, u_ood in (
            ("full_v3e", True, True, True),
            ("no_cost_aware", False, True, True),
            ("no_ewma", True, False, True),
            ("no_structural_ood", True, True, False),
            ("no_detectors", True, False, False),
        ):
            ctrl = V3EDynamicCausalController(
                estimator=est_v3e,
                ood_detector=ood_det,
                intervention_costs=costs,
                lambda_cost=best_lam,
                block_omission_penalty=best_bpen,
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
                    "false_block_rate": s["pooled_false_block_rate"],
                }
            )
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(out / "v3e_ablation.csv", index=False)

    manifest = {
        "train_seed": train_seed,
        "val_seed": val_seed,
        "test_seed": test_seed,
        "num_test_episodes_per_scenario": num_test_ep,
        "calibrated_lambda_cost": best_lam,
        "calibrated_block_omission_penalty": best_bpen,
        "step_local_best_alpha": est_v3e.best_alpha,
        "paired_v2_minus_v3e_total_loss": paired_vs_v2,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    with (out / "v3e_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return {"manifest": manifest, "bench_df": bench_df, "ewma_df": ewma_df, "abl_df": abl_df}


if __name__ == "__main__":
    res = run_v3e_suite()
    print(f"Calibrated val params: lambda_cost={res['manifest']['calibrated_lambda_cost']}, block_omission_penalty={res['manifest']['calibrated_block_omission_penalty']}")
    print("\n=== Mean Across All 6 Scenarios ===")
    print(res["bench_df"].groupby("controller")[["mean_total_loss", "cvar_90", "cvar_95", "task_accuracy", "intervention_cost", "false_block_rate"]].mean().round(4).to_string())
    print("\n=== Detector Activity (V3-E) ===")
    print(res["ewma_df"].round(3).to_string(index=False))
    print("\n=== Ablation Mean Across All 6 Scenarios ===")
    print(res["abl_df"].groupby("variant")[["mean_total_loss", "cvar_90", "cvar_95", "task_accuracy", "false_block_rate"]].mean().round(4).to_string())
    print(f"\nRuntime: {res['manifest']['runtime_seconds']}s")
