"""Repeated double cross-validation audit for the PPCP XGBoost decision model.

Ten independently shuffled outer five-fold compound splits are used. Within
each outer-training set, every XGBoost setting is tuned by a separately seeded
five-fold grouped split. All preprocessing is fitted within the relevant
training partition.
"""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RANDOM_SEEDS = list(range(20260801, 20260811))
PILOT_TIMES = (0.0, 10.0)
NUMERIC = [
    "time_min", "pilot_recovery_0min", "pilot_recovery_10min", "MW", "logP",
    "pKa_primary", "log_solubility", "log_vapor_pressure",
]
CATEGORICAL = ["volatility_class", "chemical_class"]


def build_data() -> pd.DataFrame:
    raw = pd.read_csv(DATA / "ppcp_recovery_long_curated25.csv")
    desc = pd.read_csv(DATA / "ppcp_descriptor_table_curated25.csv")
    data = raw.groupby(["compound_en", "time_min"], as_index=False)["recovery_pct"].mean()
    data = data.merge(desc, on="compound_en", how="left", validate="many_to_one")
    data["log_solubility"] = np.log10(data["water_solubility_mgL"].clip(lower=1e-6))
    data["log_vapor_pressure"] = np.log10(data["vapor_pressure_Pa"].clip(lower=1e-12))
    for time in PILOT_TIMES:
        pilot = data.loc[data["time_min"].eq(time), ["compound_en", "recovery_pct"]].rename(
            columns={"recovery_pct": f"pilot_recovery_{int(time)}min"}
        )
        data = data.merge(pilot, on="compound_en", how="left", validate="many_to_one")
    if data[["pilot_recovery_0min", "pilot_recovery_10min"]].isna().any().any():
        raise ValueError("The required prespecified measurement nodes are missing.")
    return data.reset_index(drop=True)


def grouped_splits(groups: pd.Series, seed: int, n_splits: int = 5):
    """Generate shuffled, balanced group folds without exposing test groups to training."""
    labels = np.asarray(sorted(groups.astype(str).unique()))
    rng = np.random.default_rng(seed)
    labels = rng.permutation(labels)
    chunks = np.array_split(labels, n_splits)
    group_values = groups.astype(str).to_numpy()
    for chunk in chunks:
        test_mask = np.isin(group_values, chunk)
        yield np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def candidate_grid() -> list[dict[str, object]]:
    return [
        {"max_depth": depth, "n_estimators": estimators, "reg_lambda": penalty}
        for depth, estimators, penalty in product([1, 2, 4], [100, 300], [1.0, 10.0])
    ]


def estimator(params: dict[str, object], seed: int) -> Pipeline:
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])
    model = XGBRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        learning_rate=0.03,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=float(params["reg_lambda"]),
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
    )
    return Pipeline([("features", preprocessing), ("model", model)])


def predict(params: dict[str, object], train: pd.DataFrame, test: pd.DataFrame, seed: int) -> np.ndarray:
    fit = estimator(params, seed)
    fit.fit(train[NUMERIC + CATEGORICAL], train["recovery_pct"].to_numpy(float))
    return np.ravel(fit.predict(test[NUMERIC + CATEGORICAL])).astype(float)


def utility(recovery: float, time: float, lam: float = 0.02) -> float:
    distance = abs(recovery - 100.0)
    score = 2.0 - distance / 20.0 if 80.0 <= recovery <= 120.0 else 1.0 - distance / 20.0
    return score - lam * time


def decisions(frame: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    work = frame[["compound_en", "time_min", "recovery_pct"]].copy()
    work["prediction"] = prediction
    rows: list[dict[str, object]] = []
    for compound, group in work.groupby("compound_en", sort=True):
        observed = group.set_index("time_min")["recovery_pct"].sort_index()
        fitted = group.set_index("time_min")["prediction"].sort_index().copy()
        fitted.loc[list(PILOT_TIMES)] = observed.loc[list(PILOT_TIMES)]
        grid = observed.index.tolist()
        observed_t = max(grid, key=lambda t: (utility(float(observed.loc[t]), float(t)), -float(t)))
        predicted_t = max(grid, key=lambda t: (utility(float(fitted.loc[t]), float(t)), -float(t)))
        rows.append({
            "compound_en": compound,
            "observed_t_star_min": float(observed_t),
            "predicted_t_star_min": float(predicted_t),
            "absolute_t_star_error_min": abs(float(observed_t) - float(predicted_t)),
            "exact_t_star_hit": int(observed_t == predicted_t),
        })
    return pd.DataFrame(rows)


def choose_parameters(train: pd.DataFrame, repeat_seed: int, outer_fold: int) -> tuple[int, dict[str, object], float]:
    options = candidate_grid()
    groups = train["compound_en"]
    best: tuple[int, dict[str, object], float] | None = None
    for index, params in enumerate(options):
        inner_prediction = np.empty(len(train), dtype=float)
        # All candidate settings use the same inner group partitions.
        for inner_fold, (inner_train, inner_test) in enumerate(
            grouped_splits(groups, repeat_seed + 1000 * outer_fold, 5)
        ):
            # The fitted estimator seed varies without changing validation membership.
            inner_prediction[inner_test] = predict(
                params,
                train.iloc[inner_train],
                train.iloc[inner_test],
                seed=repeat_seed + 10_000 * outer_fold + 100 * index + inner_fold,
            )
        score = float(decisions(train, inner_prediction)["absolute_t_star_error_min"].mean())
        candidate = (index, params, score)
        if best is None or candidate[2] < best[2] or (candidate[2] == best[2] and candidate[0] < best[0]):
            best = candidate
    assert best is not None
    return best


def main() -> None:
    data = build_data()
    RESULTS.mkdir(parents=True, exist_ok=True)
    repeat_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    decision_rows: list[pd.DataFrame] = []

    for repeat, seed in enumerate(RANDOM_SEEDS, start=1):
        predictions = np.empty(len(data), dtype=float)
        for outer_fold, (train_index, test_index) in enumerate(grouped_splits(data["compound_en"], seed, 5), start=1):
            train = data.iloc[train_index].reset_index(drop=True)
            test = data.iloc[test_index].reset_index(drop=True)
            candidate_id, params, inner_tmae = choose_parameters(train, seed, outer_fold)
            test_prediction = predict(params, train, test, seed + 1_000_000 * outer_fold)
            predictions[test_index] = test_prediction
            selection_rows.append({
                "repeat": repeat,
                "repeat_seed": seed,
                "outer_fold": outer_fold,
                "n_outer_train_PPCPs": int(train["compound_en"].nunique()),
                "n_outer_test_PPCPs": int(test["compound_en"].nunique()),
                "selected_candidate_id": candidate_id + 1,
                "selected_hyperparameters": json.dumps(params, sort_keys=True),
                "inner_t_star_MAE_min": inner_tmae,
            })
        oof = data[["compound_en", "time_min", "recovery_pct"]].copy()
        oof["repeat"] = repeat
        oof["repeat_seed"] = seed
        oof["xgboost_prediction"] = predictions
        postpilot = oof.loc[~oof["time_min"].isin(PILOT_TIMES)].copy()
        postpilot["absolute_error_pct"] = (postpilot["recovery_pct"] - postpilot["xgboost_prediction"]).abs()
        compound_mae = postpilot.groupby("compound_en", as_index=False)["absolute_error_pct"].mean()
        decision = decisions(oof, predictions)
        decision["repeat"] = repeat
        decision["repeat_seed"] = seed
        repeat_rows.append({
            "repeat": repeat,
            "repeat_seed": seed,
            "n_outer_test_predictions": int(len(decision)),
            "postpilot_macro_MAE_recovery_pct": float(compound_mae["absolute_error_pct"].mean()),
            "t_star_MAE_min": float(decision["absolute_t_star_error_min"].mean()),
            "exact_hit_rate_pct": float(decision["exact_t_star_hit"].mean() * 100.0),
        })
        prediction_rows.append(oof)
        decision_rows.append(decision)
        print(f"Completed repeated nested CV {repeat}/{len(RANDOM_SEEDS)}", flush=True)

    repeats = pd.DataFrame(repeat_rows)
    summary = pd.DataFrame([{
        "model": "XGBoost",
        "outer_validation": "10 repeats of grouped 5-fold outer CV",
        "inner_tuning": "Grouped 5-fold CV within each outer-training set",
        "n_independent_PPCPs": int(data["compound_en"].nunique()),
        "n_outer_test_sets": int(len(repeats) * 5),
        "postpilot_macro_MAE_mean_pct": float(repeats["postpilot_macro_MAE_recovery_pct"].mean()),
        "postpilot_macro_MAE_SD_pct": float(repeats["postpilot_macro_MAE_recovery_pct"].std(ddof=1)),
        "postpilot_macro_MAE_q025_pct": float(repeats["postpilot_macro_MAE_recovery_pct"].quantile(0.025)),
        "postpilot_macro_MAE_q975_pct": float(repeats["postpilot_macro_MAE_recovery_pct"].quantile(0.975)),
        "t_star_MAE_mean_min": float(repeats["t_star_MAE_min"].mean()),
        "t_star_MAE_SD_min": float(repeats["t_star_MAE_min"].std(ddof=1)),
        "t_star_MAE_q025_min": float(repeats["t_star_MAE_min"].quantile(0.025)),
        "t_star_MAE_q975_min": float(repeats["t_star_MAE_min"].quantile(0.975)),
        "exact_hit_rate_mean_pct": float(repeats["exact_hit_rate_pct"].mean()),
        "exact_hit_rate_SD_pct": float(repeats["exact_hit_rate_pct"].std(ddof=1)),
        "exact_hit_rate_q025_pct": float(repeats["exact_hit_rate_pct"].quantile(0.025)),
        "exact_hit_rate_q975_pct": float(repeats["exact_hit_rate_pct"].quantile(0.975)),
    }])
    selections = pd.DataFrame(selection_rows)
    pd.concat(prediction_rows, ignore_index=True).to_csv(RESULTS / "rdcv_oof_predictions.csv", index=False)
    pd.concat(decision_rows, ignore_index=True).to_csv(RESULTS / "rdcv_tstar_predictions.csv", index=False)
    selections.to_csv(RESULTS / "rdcv_hyperparameter_selection.csv", index=False)
    repeats.to_csv(RESULTS / "rdcv_repeat_metrics.csv", index=False)
    summary.to_csv(RESULTS / "Table_S12_repeated_nested_cv_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
