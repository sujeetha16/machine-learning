"""V3-C.1 experimental suite: topology generalization, action-specific validation,
feature ablation, and OOD uncertainty diagnostics.

Outputs strictly to CIRCUIT-MAS/results/v3/c1/ without modifying V2 or V3-C outputs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

from experiments.generate_causal_dataset import (
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    TOPOLOGY_FEATURE_COLUMNS,
    V3_SCENARIO_CONFIGS,
    check_split_disjointness,
    generate_scenario_split_df,
)
from models.causal_effect_estimator import (
    ACTIONS,
    ActionSpecificLinearEstimator,
    evaluate_causal_predictions,
)


def _eval_strategy(
    name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_dfs: dict[str, pd.DataFrame],
    feature_cols: tuple[str, ...],
) -> tuple[list[dict], ActionSpecificLinearEstimator]:
    est = ActionSpecificLinearEstimator(model_type="ridge", feature_cols=feature_cols)
    est.fit(train_df, val_df)
    rows: list[dict] = []
    for scen, tdf in test_dfs.items():
        for action in ACTIONS:
            pred = est.predict(tdf, action)
            m = evaluate_causal_predictions(tdf, action, pred, resid_q90=est.resid_q90[action], top_k=2)
            y_true = tdf[f"delta_{action}"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "strategy": name,
                    "scenario": scen,
                    "action": action,
                    "n_samples": len(tdf),
                    "label_std": float(np.std(y_true)),
                    **m,
                }
            )
    return rows, est


def run_v3c1_suite(
    output_dir: str = "results/v3/c1",
    num_train_ep: int = 80,
    num_val_ep: int = 40,
    num_test_ep: int = 100,
    train_seed: int = 7001,
    val_seed: int = 9001,
    test_seed: int = 1001,
) -> dict:
    t0 = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Generate strictly disjoint splits for all 6 scenarios
    train_dfs = {
        scen: generate_scenario_split_df(cfg, train_seed, num_train_ep, "train", scen)
        for scen, cfg in V3_SCENARIO_CONFIGS.items()
    }
    val_dfs = {
        scen: generate_scenario_split_df(cfg, val_seed, num_val_ep, "val", scen)
        for scen, cfg in V3_SCENARIO_CONFIGS.items()
    }
    test_dfs = {
        scen: generate_scenario_split_df(cfg, test_seed, num_test_ep, "test", scen)
        for scen, cfg in V3_SCENARIO_CONFIGS.items()
    }

    for scen in V3_SCENARIO_CONFIGS:
        assert check_split_disjointness(train_dfs[scen], val_dfs[scen], test_dfs[scen])

    # Training distribution strategies (A-E)
    tr_indist = train_dfs["in_distribution"]
    va_indist = val_dfs["in_distribution"]

    non_topo_scens = ("in_distribution", "source_reliability_shift", "shared_source_dependence_shift", "agent_reliability_shift")
    tr_non_topo = pd.concat([train_dfs[s] for s in non_topo_scens], ignore_index=True)
    va_non_topo = pd.concat([val_dfs[s] for s in non_topo_scens], ignore_index=True)

    loo_scens = tuple(s for s in V3_SCENARIO_CONFIGS if s != "combined_shift")
    tr_loo = pd.concat([train_dfs[s] for s in loo_scens], ignore_index=True)
    va_loo = pd.concat([val_dfs[s] for s in loo_scens], ignore_index=True)

    tr_all = pd.concat(list(train_dfs.values()), ignore_index=True)
    va_all = pd.concat(list(val_dfs.values()), ignore_index=True)

    all_rows: list[dict] = []
    strategies = [
        ("A_indist_base_feats", tr_indist, va_indist, FEATURE_COLUMNS),
        ("B_indist_topo_feats", tr_indist, va_indist, EXTENDED_FEATURE_COLUMNS),
        ("C_mixed_nontopo_base_feats", tr_non_topo, va_non_topo, FEATURE_COLUMNS),
        ("D_loo_no_combined_topo_feats", tr_loo, va_loo, EXTENDED_FEATURE_COLUMNS),
        ("E_all_mixed_topo_feats", tr_all, va_all, EXTENDED_FEATURE_COLUMNS),
    ]
    fitted_models: dict[str, ActionSpecificLinearEstimator] = {}
    for name, tr_df, va_df, fcols in strategies:
        rows, est = _eval_strategy(name, tr_df, va_df, test_dfs, fcols)
        all_rows.extend(rows)
        fitted_models[name] = est

    strat_df = pd.DataFrame(all_rows)
    strat_df.to_csv(out / "v3c1_generalization_comparison.csv", index=False)

    # Feature ablation on Strategy D (holdout = combined_shift unseen!)
    deg_cols = FEATURE_COLUMNS + (
        "sender_in_degree",
        "sender_out_degree",
        "receiver_in_degree",
        "receiver_out_degree",
        "graph_num_edges",
    )
    shortcut_cols = FEATURE_COLUMNS + (
        "shortcut_res_a_exec_exists",
        "shortcut_res_b_exec_exists",
        "res_b_verifier_exists",
        "outage_detected",
    )
    path_cols = FEATURE_COLUMNS + (
        "alt_paths_from_sender",
        "shortest_path_receiver_exec",
    )
    ablation_rows: list[dict] = []
    for abl_name, fcols in (
        ("base_16", FEATURE_COLUMNS),
        ("plus_degrees", deg_cols),
        ("plus_shortcuts_outage", shortcut_cols),
        ("plus_alt_paths", path_cols),
        ("full_extended_27", EXTENDED_FEATURE_COLUMNS),
    ):
        rows, _ = _eval_strategy(abl_name, tr_loo, va_loo, test_dfs, fcols)
        ablation_rows.extend(rows)
    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(out / "v3c1_feature_ablation.csv", index=False)

    # OOD / Shift detection using standardized L2 distance from in_distribution training features
    ood_scaler = StandardScaler()
    x_tr_ext = ood_scaler.fit_transform(tr_indist.loc[:, list(EXTENDED_FEATURE_COLUMNS)].to_numpy(dtype=np.float64))
    tr_dists = np.linalg.norm(x_tr_ext, axis=1)
    tr_dist_p95 = float(np.quantile(tr_dists, 0.95))

    est_b = fitted_models["B_indist_topo_feats"]
    ood_rows: list[dict] = []
    all_test_d: list[float] = []
    all_test_e: list[float] = []
    for scen, tdf in test_dfs.items():
        x_te = ood_scaler.transform(tdf.loc[:, list(EXTENDED_FEATURE_COLUMNS)].to_numpy(dtype=np.float64))
        dists = np.linalg.norm(x_te, axis=1)
        pred_blk = est_b.predict(tdf, "block")
        abs_err = np.abs(tdf["delta_block"].to_numpy(dtype=np.float64) - pred_blk)
        ood_flag_rate = float(np.mean(dists > tr_dist_p95))
        q90_base = est_b.resid_q90["block"]
        # Conservative OOD-scaled interval: widen by (1 + 0.25 * is_ood)
        widened = q90_base * np.where(dists > tr_dist_p95, 1.35, 1.0)
        ood_rows.append(
            {
                "scenario": scen,
                "mean_ood_distance": float(np.mean(dists)),
                "ood_flag_rate_p95": ood_flag_rate,
                "mean_abs_err_block": float(np.mean(abs_err)),
                "base_pi90_coverage": float(np.mean(abs_err <= q90_base)),
                "conservative_pi90_coverage": float(np.mean(abs_err <= widened)),
            }
        )
        all_test_d.extend(dists.tolist())
        all_test_e.extend(abs_err.tolist())

    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(out / "v3c1_ood_uncertainty.csv", index=False)
    ood_corr = float(stats.spearmanr(all_test_d, all_test_e).statistic)

    # Save manifest
    manifest = {
        "train_seed": train_seed,
        "val_seed": val_seed,
        "test_seed": test_seed,
        "num_train_ep_per_scenario": num_train_ep,
        "num_val_ep_per_scenario": num_val_ep,
        "num_test_ep_per_scenario": num_test_ep,
        "num_base_features": len(FEATURE_COLUMNS),
        "num_topology_features": len(TOPOLOGY_FEATURE_COLUMNS),
        "num_extended_features": len(EXTENDED_FEATURE_COLUMNS),
        "ood_distance_p95_threshold": tr_dist_p95,
        "ood_distance_vs_abs_err_spearman": ood_corr,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    with (out / "v3c1_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return {"manifest": manifest, "strat_df": strat_df, "abl_df": abl_df, "ood_df": ood_df}


if __name__ == "__main__":
    res = run_v3c1_suite()
    print("=== V3-C.1 Manifest ===")
    print(json.dumps(res["manifest"], indent=2))
    df = res["strat_df"]
    print("\n=== Unseen combined_shift (block action) ===")
    sub = df[(df["scenario"] == "combined_shift") & (df["action"] == "block")][
        ["strategy", "mae", "rmse", "spearman_rho", "sign_accuracy", "top2_precision", "pi90_coverage"]
    ]
    print(sub.round(4).to_string(index=False))
    print("\n=== topology_shift (block action) ===")
    sub2 = df[(df["scenario"] == "topology_shift") & (df["action"] == "block")][
        ["strategy", "mae", "rmse", "spearman_rho", "sign_accuracy", "top2_precision", "pi90_coverage"]
    ]
    print(sub2.round(4).to_string(index=False))
    print("\n=== OOD Distance & Conservative Coverage ===")
    print(res["ood_df"].round(4).to_string(index=False))
