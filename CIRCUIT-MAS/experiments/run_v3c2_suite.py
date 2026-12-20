"""End-to-end V3-C.2 experimental suite saving strictly to CIRCUIT-MAS/results/v3/c2/."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.evaluate import paired_difference_test
from experiments.generate_causal_dataset import V3_SCENARIO_CONFIGS, check_split_disjointness, generate_scenario_split_df
from models.interaction_causal_estimators import (
    ACTIONS,
    StructuralOODDetector,
    V3C2CausalEstimator,
    compute_decision_metrics,
    compute_regression_metrics,
)

MODEL_NAMES = ("ridge", "lasso", "interaction_ridge", "random_forest", "hist_gb")


def run_v3c2_suite(
    output_dir: str = "results/v3/c2",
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

    train_dfs = {
        s: generate_scenario_split_df(cfg, train_seed, num_train_ep, "train", s)
        for s, cfg in V3_SCENARIO_CONFIGS.items()
    }
    val_dfs = {
        s: generate_scenario_split_df(cfg, val_seed, num_val_ep, "val", s)
        for s, cfg in V3_SCENARIO_CONFIGS.items()
    }
    test_dfs = {
        s: generate_scenario_split_df(cfg, test_seed, num_test_ep, "test", s)
        for s, cfg in V3_SCENARIO_CONFIGS.items()
    }
    for s in V3_SCENARIO_CONFIGS:
        assert check_split_disjointness(train_dfs[s], val_dfs[s], test_dfs[s])

    # Use LOO mixed training (all scenarios EXCEPT combined_shift -> completely unseen combined_shift!)
    loo_scens = tuple(s for s in V3_SCENARIO_CONFIGS if s != "combined_shift")
    tr_loo = pd.concat([train_dfs[s] for s in loo_scens], ignore_index=True)
    va_loo = pd.concat([val_dfs[s] for s in loo_scens], ignore_index=True)

    reg_rows: list[dict] = []
    dec_rows: list[dict] = []
    fitted: dict[str, V3C2CausalEstimator] = {}

    for mname in MODEL_NAMES:
        est = V3C2CausalEstimator(mname)
        est.fit(tr_loo, va_loo)
        fitted[mname] = est
        for scen, tdf in test_dfs.items():
            preds = {a: est.predict(tdf, a) for a in ACTIONS}
            for a in ACTIONS:
                yt = tdf[f"delta_{a}"].to_numpy(dtype=np.float64)
                rm = compute_regression_metrics(yt, preds[a], q90=est.resid_q90_ood[a])
                reg_rows.append({"model": mname, "scenario": scen, "action": a, "n_samples": len(tdf), **rm})
            dm = compute_decision_metrics(tdf, preds)
            dec_rows.append({"model": mname, "scenario": scen, "n_samples": len(tdf), **dm})

    reg_df = pd.DataFrame(reg_rows)
    dec_df = pd.DataFrame(dec_rows)
    reg_df.to_csv(out / "v3c2_action_metrics.csv", index=False)
    dec_df.to_csv(out / "v3c2_decision_metrics.csv", index=False)

    # Paired test: interaction_ridge vs ridge on topology_shift and combined_shift (block MAE)
    paired_stats = {}
    for scen in ("in_distribution", "topology_shift", "combined_shift"):
        tdf = test_dfs[scen]
        yt = tdf["delta_block"].to_numpy(dtype=np.float64)
        e_ridge = np.abs(yt - fitted["ridge"].predict(tdf, "block"))
        e_inter = np.abs(yt - fitted["interaction_ridge"].predict(tdf, "block"))
        paired_stats[scen] = paired_difference_test(e_ridge, e_inter)

    # Structural OOD detector vs. standardized L2 detector (fit on in_distribution)
    det = StructuralOODDetector()
    det.fit(train_dfs["in_distribution"])
    ood_rows = []
    for scen, tdf in test_dfs.items():
        struct_flags = det.detect_structural(tdf)
        l2_flags, l2_dists = det.detect_l2(tdf)
        ood_rows.append(
            {
                "scenario": scen,
                "structural_ood_rate": float(np.mean(struct_flags)),
                "l2_ood_rate": float(np.mean(l2_flags)),
                "mean_l2_distance": float(np.mean(l2_dists)),
            }
        )
    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(out / "v3c2_structural_ood.csv", index=False)

    manifest = {
        "train_seed": train_seed,
        "val_seed": val_seed,
        "test_seed": test_seed,
        "train_regime": "LOO_mixed_no_combined_shift",
        "models": list(MODEL_NAMES),
        "best_params": {m: fitted[m].best_param for m in MODEL_NAMES},
        "paired_abs_err_ridge_minus_interaction_ridge": paired_stats,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    with (out / "v3c2_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return {"manifest": manifest, "reg_df": reg_df, "dec_df": dec_df, "ood_df": ood_df}


if __name__ == "__main__":
    res = run_v3c2_suite()
    print("=== V3-C.2 topology_shift (block) ===")
    r = res["reg_df"]
    print(r[(r["scenario"] == "topology_shift") & (r["action"] == "block")][["model", "mae", "rmse", "spearman_rho", "sign_accuracy", "pi90_coverage"]].round(4).to_string(index=False))
    print("\n=== V3-C.2 unseen combined_shift (block) ===")
    print(r[(r["scenario"] == "combined_shift") & (r["action"] == "block")][["model", "mae", "rmse", "spearman_rho", "sign_accuracy", "pi90_coverage"]].round(4).to_string(index=False))
    print("\n=== Decision Metrics (mean across all 6 scenarios) ===")
    print(res["dec_df"].groupby("model")[["best_action_accuracy", "policy_regret", "incorrect_intervention_rate", "allow_optimal_accuracy"]].mean().round(4).to_string())
    print("\n=== Structural OOD vs L2 OOD ===")
    print(res["ood_df"].round(4).to_string(index=False))
    print(f"\nRuntime: {res['manifest']['runtime_seconds']}s")
