"""Nested LOAO evaluation of calibration-assisted drying-time selection in PPCPs.

The prediction task is intentionally limited to the fixed HLB-MeOH PPCP workflow.
For each held-out compound, its observed 0- and 10-min pilot recoveries are
available before recommendation; all other time points remain held out.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RANDOM_SEED = 20260727
PILOT_TIMES = (0.0, 10.0)
NUMERIC = ["time_min", "pilot_recovery_0min", "pilot_recovery_10min", "MW", "logP", "pKa_primary", "log_solubility", "log_vapor_pressure"]
CATEGORICAL = ["volatility_class", "chemical_class"]


def utility_score(recovery: float, time_min: float, lam: float = 0.02) -> float:
    distance = abs(recovery - 100.0)
    utility = 2.0 - distance / 20.0 if 80.0 <= recovery <= 120.0 else 1.0 - distance / 20.0
    return utility - lam * time_min


def build_data() -> pd.DataFrame:
    raw = pd.read_csv(DATA / "ppcp_recovery_long_curated25.csv")
    desc = pd.read_csv(DATA / "ppcp_descriptor_table_curated25.csv")
    data = raw.groupby(["compound_en", "time_min"], as_index=False)["recovery_pct"].mean().merge(desc, on="compound_en", how="left", validate="many_to_one")
    data["log_solubility"] = np.log10(data["water_solubility_mgL"].clip(lower=1e-6))
    data["log_vapor_pressure"] = np.log10(data["vapor_pressure_Pa"].clip(lower=1e-12))
    for pilot_time in PILOT_TIMES:
        pilot = data.loc[data["time_min"].eq(pilot_time), ["compound_en", "recovery_pct"]].rename(
            columns={"recovery_pct": f"pilot_recovery_{int(pilot_time)}min"}
        )
        data = data.merge(pilot, on="compound_en", how="left", validate="many_to_one")
    if data[["pilot_recovery_0min", "pilot_recovery_10min"]].isna().any().any():
        raise ValueError("Every PPCP must contain the two prespecified pilot times.")
    return data.reset_index(drop=True)


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median"))]), NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])


def mlr_preprocessor() -> Pipeline:
    """Fixed additive OLS baseline using the numeric descriptors only."""
    return Pipeline([("impute", SimpleImputer(strategy="median"))])


def linear_design(frame: pd.DataFrame, fill_values: dict[str, float]) -> pd.DataFrame:
    output = pd.DataFrame(index=frame.index)
    time = frame["time_min"].astype(float)
    output["time_min"] = time
    output["time_sq"] = time**2
    for feature in NUMERIC[1:]:
        values = frame[feature].fillna(fill_values[feature]).astype(float)
        output[feature] = values
        output[f"time_x_{feature}"] = time * values
    # Ridge regularization permits complete dummy coding without a singular fit.
    encoded = pd.get_dummies(
        frame[CATEGORICAL].fillna("Unknown").astype(str),
        prefix=["volatility", "class"],
        dtype=float,
        drop_first=False,
    )
    for column in encoded.columns:
        output[column] = encoded[column]
        output[f"time_x_{column}"] = time * encoded[column]
    return output


def candidate_grid() -> dict[str, list[dict[str, object]]]:
    return {
        # Ordinary MLR is a fixed, prespecified additive numerical baseline.
        "MLR": [{"fit_intercept": True}],
        "Ridge": [{"alpha": float(value)} for value in np.logspace(-3, 4, 12)],
        "PLS": [
            {"n_components": components, "scale": scale, "max_iter": maximum}
            for components, scale, maximum in product(range(1, 4), [False, True], [500, 1000])
        ],
        "Random forest": [
            {"max_depth": depth, "min_samples_leaf": leaf, "max_features": fraction}
            for depth, leaf, fraction in product([3, 5, None], [2, 5], [0.6, 1.0])
        ],
        "XGBoost": [
            {"max_depth": depth, "n_estimators": estimators, "reg_lambda": penalty}
            for depth, estimators, penalty in product([1, 2, 4], [100, 300], [1.0, 10.0])
        ],
    }


def model(name: str, params: dict[str, object]) -> object:
    if name == "MLR":
        return Pipeline([("features", mlr_preprocessor()), ("model", LinearRegression(fit_intercept=bool(params["fit_intercept"])))])
    if name == "Ridge":
        return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=float(params["alpha"])))])
    if name == "PLS":
        return Pipeline([("features", preprocessor()), ("model", PLSRegression(n_components=int(params["n_components"]), scale=bool(params["scale"]), max_iter=int(params["max_iter"])))])
    if name == "Random forest":
        return Pipeline([("features", preprocessor()), ("model", RandomForestRegressor(n_estimators=200, max_depth=params["max_depth"], min_samples_leaf=int(params["min_samples_leaf"]), max_features=float(params["max_features"]), random_state=RANDOM_SEED, n_jobs=4))])
    if name == "XGBoost":
        return Pipeline([("features", preprocessor()), ("model", XGBRegressor(n_estimators=int(params["n_estimators"]), max_depth=int(params["max_depth"]), learning_rate=0.03, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=float(params["reg_lambda"]), objective="reg:squarederror", random_state=RANDOM_SEED, n_jobs=4))])
    raise ValueError(name)


def fit_predict(name: str, params: dict[str, object], train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    estimator = model(name, params)
    if name == "MLR":
        train_x = train[NUMERIC]
        test_x = test[NUMERIC]
    elif name == "Ridge":
        fill_values = {}
        for feature in NUMERIC[1:]:
            median = train[feature].median()
            fill_values[feature] = 0.0 if pd.isna(median) else float(median)
        train_x = linear_design(train, fill_values)
        test_x = linear_design(test, fill_values).reindex(columns=train_x.columns, fill_value=0.0)
    else:
        train_x = train[NUMERIC + CATEGORICAL]
        test_x = test[NUMERIC + CATEGORICAL]
    estimator.fit(train_x, train["recovery_pct"].to_numpy(dtype=float))
    return np.ravel(estimator.predict(test_x)).astype(float)


def decision_table(frame: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    work = frame[["compound_en", "time_min", "recovery_pct"]].copy()
    work["prediction"] = prediction
    rows = []
    for compound, group in work.groupby("compound_en", sort=True):
        observed = group.set_index("time_min")["recovery_pct"].sort_index()
        predicted = group.set_index("time_min")["prediction"].sort_index().copy()
        predicted.loc[list(PILOT_TIMES)] = observed.loc[list(PILOT_TIMES)]
        grid = observed.index.tolist()
        observed_t = max(grid, key=lambda value: (utility_score(float(observed.loc[value]), float(value)), -float(value)))
        predicted_t = max(grid, key=lambda value: (utility_score(float(predicted.loc[value]), float(value)), -float(value)))
        rows.append({
            "compound_en": compound,
            "observed_t_star_min": observed_t,
            "predicted_t_star_min": predicted_t,
            "absolute_t_star_error_min": abs(predicted_t - observed_t),
            "exact_t_star_hit": int(predicted_t == observed_t),
        })
    return pd.DataFrame(rows)


def choose_parameters(name: str, train: pd.DataFrame, options: list[dict[str, object]]) -> tuple[int, dict[str, object], float]:
    groups = train["compound_en"].to_numpy()
    splitter = GroupKFold(n_splits=5)
    best = (-1, {}, np.inf)
    for candidate_id, params in enumerate(options):
        prediction = np.empty(len(train), dtype=float)
        for train_index, test_index in splitter.split(train, train["recovery_pct"], groups):
            prediction[test_index] = fit_predict(name, params, train.iloc[train_index], train.iloc[test_index])
        score = float(decision_table(train, prediction)["absolute_t_star_error_min"].mean())
        if score < best[2]:
            best = (candidate_id, params, score)
    return best


def run_fold(data: pd.DataFrame, compound: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = data.loc[~data["compound_en"].eq(compound)].reset_index(drop=True)
    test = data.loc[data["compound_en"].eq(compound)].reset_index(drop=True)
    output = test.copy()
    selections = []
    for name, options in candidate_grid().items():
        candidate_id, params, inner_error = choose_parameters(name, train, options)
        output[name.lower().replace(" ", "_") + "_prediction"] = fit_predict(name, params, train, test)
        selections.append({"held_out_compound": compound, "model": name, "candidate_count": len(options), "selected_candidate_id": candidate_id + 1, "selected_hyperparameters": json.dumps(params, sort_keys=True), "inner_t_star_MAE_min": inner_error})
    return output, pd.DataFrame(selections)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outer-compound", required=True)
    args = parser.parse_args()
    data = build_data()
    if args.outer_compound not in set(data["compound_en"]):
        raise ValueError(args.outer_compound)
    prediction, selections = run_fold(data, args.outer_compound)
    name = args.outer_compound.replace(" ", "_")
    prediction.to_csv(DATA / f"ppcp_calibration_fold_predictions_{name}.csv", index=False)
    selections.to_csv(DATA / f"ppcp_calibration_fold_selection_{name}.csv", index=False)
    print(f"Wrote PPCP fold: {args.outer_compound}")


if __name__ == "__main__":
    main()
