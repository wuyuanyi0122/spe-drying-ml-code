"""Evaluate PPCP XGBoost SHAP rank stability across folds and random seeds.

SHAP values are calculated for held-out post-pilot points only. The analysis
tests attribution-ranking reproducibility; it does not interpret SHAP values
as causal physicochemical effects.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from modeling_core import CATEGORICAL, NUMERIC, PILOT_TIMES, build_data, model


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SEEDS = list(range(20260730, 20260750))


def grouped_feature_indices(transformed_names: list[str]) -> dict[str, list[int]]:
    indices: dict[str, list[int]] = {}
    for feature in NUMERIC:
        indices[feature] = [transformed_names.index(f"numeric__{feature}")]
    for feature in CATEGORICAL:
        indices[feature] = [
            index for index, name in enumerate(transformed_names) if name.startswith(f"categorical__{feature}_")
        ]
    return indices


def rank_similarity(rank_matrix: pd.DataFrame) -> dict[str, float]:
    correlations: list[float] = []
    jaccards: list[float] = []
    for first, second in itertools.combinations(rank_matrix.index, 2):
        correlations.append(float(rank_matrix.loc[first].corr(rank_matrix.loc[second], method="spearman")))
        first_top = set(rank_matrix.columns[rank_matrix.loc[first].le(3)])
        second_top = set(rank_matrix.columns[rank_matrix.loc[second].le(3)])
        jaccards.append(len(first_top & second_top) / len(first_top | second_top))
    return {
        "median_pairwise_spearman_rank_correlation": float(np.nanmedian(correlations)),
        "minimum_pairwise_spearman_rank_correlation": float(np.nanmin(correlations)),
        "median_top3_jaccard_similarity": float(np.nanmedian(jaccards)),
        "minimum_top3_jaccard_similarity": float(np.nanmin(jaccards)),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    selections_path = RESULTS / "nested_loo_fold_selection.csv"
    if not selections_path.exists():
        raise FileNotFoundError("Run scripts/01_run_nested_loo_benchmark.py before this script.")
    selections = pd.read_csv(selections_path)
    data = build_data()
    rows: list[dict[str, object]] = []

    for compound in sorted(data["compound_en"].astype(str).unique()):
        selected = selections.loc[
            selections["held_out_compound"].eq(compound) & selections["model"].eq("XGBoost"),
            "selected_hyperparameters",
        ]
        if len(selected) != 1:
            raise ValueError(f"No unique XGBoost setting for {compound}.")
        parameters = json.loads(selected.iloc[0])
        train = data.loc[~data["compound_en"].eq(compound)].reset_index(drop=True)
        test = data.loc[data["compound_en"].eq(compound)].reset_index(drop=True)
        postpilot = ~test["time_min"].isin(PILOT_TIMES).to_numpy()

        for seed in SEEDS:
            estimator = model("XGBoost", parameters)
            estimator.named_steps["model"].set_params(random_state=seed)
            estimator.fit(train[NUMERIC + CATEGORICAL], train["recovery_pct"].to_numpy(float))
            transformer = estimator.named_steps["features"]
            transformed = transformer.transform(test[NUMERIC + CATEGORICAL])
            names = list(transformer.get_feature_names_out())
            shap_values = np.asarray(shap.TreeExplainer(estimator.named_steps["model"]).shap_values(transformed), dtype=float)
            for feature, indices in grouped_feature_indices(names).items():
                feature_values = shap_values[postpilot][:, indices].sum(axis=1)
                rows.append(
                    {
                        "seed": seed,
                        "held_out_compound": compound,
                        "feature": feature,
                        "mean_abs_shap": float(np.mean(np.abs(feature_values))),
                    }
                )
        print(f"Completed SHAP stability analysis: {compound}", flush=True)

    values = pd.DataFrame(rows)
    values.to_csv(RESULTS / "shap_seed_fold_importance.csv", index=False)

    # Fold stability is evaluated at the first prespecified seed.
    fold_values = values.loc[values["seed"].eq(SEEDS[0])].copy()
    fold_values["rank_within_outer_fold"] = fold_values.groupby("held_out_compound")["mean_abs_shap"].rank(
        ascending=False, method="min"
    )
    fold_values.to_csv(RESULTS / "shap_outer_fold_ranks.csv", index=False)
    fold_summary = (
        fold_values.groupby("feature", as_index=False)
        .agg(
            median_outer_fold_rank=("rank_within_outer_fold", "median"),
            outer_fold_rank_q25=("rank_within_outer_fold", lambda values: values.quantile(0.25)),
            outer_fold_rank_q75=("rank_within_outer_fold", lambda values: values.quantile(0.75)),
            top3_outer_fold_frequency_pct=("rank_within_outer_fold", lambda values: values.le(3).mean() * 100.0),
        )
    )
    fold_summary = fold_summary.sort_values("median_outer_fold_rank").reset_index(drop=True)

    seed_values = values.groupby(["seed", "feature"], as_index=False)["mean_abs_shap"].mean()
    seed_values["rank_within_seed"] = seed_values.groupby("seed")["mean_abs_shap"].rank(ascending=False, method="min")
    seed_summary = (
        seed_values.groupby("feature", as_index=False)
        .agg(
            median_seed_rank=("rank_within_seed", "median"),
            seed_rank_q25=("rank_within_seed", lambda values: values.quantile(0.25)),
            seed_rank_q75=("rank_within_seed", lambda values: values.quantile(0.75)),
            top3_seed_frequency_pct=("rank_within_seed", lambda values: values.le(3).mean() * 100.0),
        )
    )
    seed_summary = seed_summary.sort_values("median_seed_rank").reset_index(drop=True)

    table = fold_summary.merge(seed_summary, on="feature", how="inner", validate="one_to_one")
    table.to_csv(RESULTS / "Table_S10_SHAP_rank_stability.csv", index=False)

    fold_matrix = fold_values.pivot(index="held_out_compound", columns="feature", values="rank_within_outer_fold")
    seed_matrix = seed_values.pivot(index="seed", columns="feature", values="rank_within_seed")
    metrics = pd.DataFrame(
        [
            {"analysis": "outer-fold rank stability", "n_units": len(fold_matrix), **rank_similarity(fold_matrix)},
            {"analysis": "random-seed rank stability", "n_units": len(seed_matrix), **rank_similarity(seed_matrix)},
        ]
    )
    metrics.to_csv(RESULTS / "SHAP_rank_stability_metrics.csv", index=False)
    print("Wrote Table_S10_SHAP_rank_stability.csv and SHAP_rank_stability_metrics.csv")


if __name__ == "__main__":
    main()
