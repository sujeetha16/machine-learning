"""End-to-end V3-C causal validation experiment across all 6 V3-B scenarios."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from experiments.generate_causal_dataset import (
    V3_SCENARIO_CONFIGS,
    check_split_disjointness,
    generate_scenario_split_df,
)
from models.causal_effect_estimator import (
    ACTIONS,
    ActionSpecificLinearEstimator,
    ClaimErrorProbBaseline,
    MeanEffectBaseline,
    V2HeuristicBaseline,
    evaluate_causal_predictions,
)


def run_v3c_validation(
    output_dir: str = "results/v3",
    num_train_ep: int = 120,
    num_val_ep: int = 60,
    num_test_ep: int = 100,
    train_seed: int = 7001,
    val_seed: int = 9001,
    test_seed: int = 1001,
) -> dict:
    t0 = time.perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Train and validate strictly on in_distribution (plus verify zero split leakage)
    in_dist_cfg = V3_SCENARIO_CONFIGS["in_distribution"]
    train_df = generate_scenario_split_df(in_dist_cfg, train_seed, num_train_ep, "train", "in_distribution")
    val_df = generate_scenario_split_df(in_dist_cfg, val_seed, num_val_ep, "val", "in_distribution")
    test_dfs = {
        scen: generate_scenario_split_df(cfg_path, test_seed, num_test_ep, "test", scen)
        for scen, cfg_path in V3_SCENARIO_CONFIGS.items()
    }
    assert check_split_disjointness(train_df, val_df, test_dfs["in_distribution"])

    # Fit all 5 estimators strictly on train_df (alpha selection on val_df only!)
    estimators = [
        MeanEffectBaseline(),
        ClaimErrorProbBaseline(),
        V2HeuristicBaseline(),
        ActionSpecificLinearEstimator(model_type="ridge"),
        ActionSpecificLinearEstimator(model_type="lasso"),
    ]
    for est in estimators:
        est.fit(train_df, val_df)

    # Evaluate across all 6 shift regimes and all 3 intervention actions
    rows = []
    for scen, tdf in test_dfs.items():
        for est in estimators:
            for action in ACTIONS:
                pred = est.predict(tdf, action)
                q90 = est.resid_q90[action]
                m = evaluate_causal_predictions(tdf, action, pred, resid_q90=q90, top_k=2)
                rows.append(
                    {
                        "scenario": scen,
                        "estimator": est.name,
                        "action": action,
                        "n_samples": len(tdf),
                        **m,
                    }
                )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out / "v3c_causal_validation.csv", index=False)

    # Save dataset summary manifest
    manifest = {
        "train_seed": train_seed,
        "val_seed": val_seed,
        "test_seed": test_seed,
        "num_train_samples": int(len(train_df)),
        "num_val_samples": int(len(val_df)),
        "test_samples_per_scenario": {k: int(len(v)) for k, v in test_dfs.items()},
        "splits_disjoint": True,
        "ridge_best_alpha": estimators[3].best_alpha,
        "lasso_best_alpha": estimators[4].best_alpha,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    with (out / "v3c_validation_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return {"manifest": manifest, "results_df": results_df}


if __name__ == "__main__":
    res = run_v3c_validation()
    df = res["results_df"]
    print("=== V3-C Validation Manifest ===")
    print(json.dumps(res["manifest"], indent=2))
    print("\n=== Mean Across Scenarios (block action) ===")
    sub = df[df["action"] == "block"].groupby("estimator")[["mae", "rmse", "spearman_rho", "sign_accuracy", "top2_precision", "pi90_coverage"]].mean()
    print(sub.round(4).to_string())
