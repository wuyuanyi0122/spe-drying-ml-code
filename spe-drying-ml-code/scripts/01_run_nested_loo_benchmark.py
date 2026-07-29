"""Run the formal nested leave-one-compound-out PPCP benchmark.

Each held-out PPCP is predicted from a model trained on the other 24 PPCPs.
All hyperparameter selection occurs in five-fold GroupKFold within the outer
training data. Observed 0- and 10-min recovery means are prespecified pilot
measurements; only 5-, 15-, and 20-min predictions are scored for recovery.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from modeling_core import PILOT_TIMES, build_data, run_fold, utility_score


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODEL_COLUMNS = {
    "OLS MLR": "mlr_prediction",
    "Ridge MLR": "ridge_prediction",
    "PLS": "pls_prediction",
    "Random forest": "random_forest_prediction",
    "XGBoost": "xgboost_prediction",
}


def tstar_table(frame: pd.DataFrame, prediction_column: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for compound, group in frame.groupby("compound_en", sort=True):
        observed = group.set_index("time_min")["recovery_pct"].sort_index()
        predicted = group.set_index("time_min")[prediction_column].sort_index().copy()
        # Pilot values are experimentally observed before the other candidates are ranked.
        predicted.loc[list(PILOT_TIMES)] = observed.loc[list(PILOT_TIMES)]
        grid = observed.index.to_list()
        observed_t = max(grid, key=lambda time: (utility_score(float(observed.loc[time]), float(time)), -float(time)))
        predicted_t = max(grid, key=lambda time: (utility_score(float(predicted.loc[time]), float(time)), -float(time)))
        rows.append(
            {
                "compound_en": compound,
                "observed_t_star_min": float(observed_t),
                "predicted_t_star_min": float(predicted_t),
                "absolute_t_star_error_min": abs(float(observed_t) - float(predicted_t)),
                "exact_t_star_hit": int(observed_t == predicted_t),
            }
        )
    return pd.DataFrame(rows)


def summary_table(oof: pd.DataFrame, tstar: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    postpilot = ~oof["time_min"].isin(PILOT_TIMES)
    for name, column in MODEL_COLUMNS.items():
        errors = (oof.loc[postpilot, "recovery_pct"] - oof.loc[postpilot, column]).abs()
        compound_mae = pd.DataFrame(
            {"compound_en": oof.loc[postpilot, "compound_en"].to_numpy(), "absolute_error": errors.to_numpy()}
        ).groupby("compound_en", as_index=False)["absolute_error"].mean()
        decision = tstar.loc[tstar["model"].eq(name)]
        rows.append(
            {
                "model": name,
                "n_independent_PPCPs": int(oof["compound_en"].nunique()),
                "n_postpilot_predictions": int(postpilot.sum()),
                "postpilot_macro_MAE_recovery_pct": float(compound_mae["absolute_error"].mean()),
                "t_star_MAE_min": float(decision["absolute_t_star_error_min"].mean()),
                "exact_hit_rate_pct": float(decision["exact_t_star_hit"].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick-test", action="store_true", help="Run only the first outer fold to verify the environment.")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    data = build_data()
    compounds = sorted(data["compound_en"].astype(str).unique())
    if args.quick_test:
        compounds = compounds[:1]

    prediction_parts: list[pd.DataFrame] = []
    selection_parts: list[pd.DataFrame] = []
    for index, compound in enumerate(compounds, start=1):
        prediction, selection = run_fold(data, compound)
        prediction_parts.append(prediction)
        selection_parts.append(selection)
        print(f"Completed outer fold {index}/{len(compounds)}: {compound}", flush=True)

    oof = pd.concat(prediction_parts, ignore_index=True).sort_values(["compound_en", "time_min"]).reset_index(drop=True)
    selections = pd.concat(selection_parts, ignore_index=True).sort_values(["held_out_compound", "model"]).reset_index(drop=True)
    oof.to_csv(RESULTS / "nested_loo_oof_predictions.csv", index=False)
    selections.to_csv(RESULTS / "nested_loo_fold_selection.csv", index=False)

    if args.quick_test:
        print("Quick test completed. Full benchmark outputs require running without --quick-test.")
        return

    decisions = []
    for name, column in MODEL_COLUMNS.items():
        table = tstar_table(oof, column)
        table.insert(0, "model", name)
        decisions.append(table)
    tstar = pd.concat(decisions, ignore_index=True)
    tstar.to_csv(RESULTS / "nested_loo_tstar_predictions.csv", index=False)
    summary = summary_table(oof, tstar)
    summary.to_csv(RESULTS / "nested_loo_model_metrics.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
