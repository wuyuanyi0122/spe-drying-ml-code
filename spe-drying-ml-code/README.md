# SPE drying machine-learning code

This repository contains the key Python code used for the formal PPCP machine-learning analysis in the revised SPE drying manuscript. It is intentionally a code-only release: no experimental recovery data, compound descriptors, feature matrices, manuscript files, or generated results are included.

## Included scripts

| Script | Purpose |
| --- | --- |
| `scripts/modeling_core.py` | Feature construction, utility function, model specifications, inner grouped tuning, and a single outer leave-one-compound-out fold. |
| `scripts/01_run_nested_loo_benchmark.py` | Full nested leave-one-compound-out benchmark for OLS MLR, ridge MLR, PLS, random forest, and XGBoost. |
| `scripts/03_repeated_nested_cv.py` | Repeated double cross-validation audit of XGBoost. |
| `scripts/04_shap_rank_stability.py` | SHAP rank-stability analysis across held-out PPCPs and random seeds. |

## Environment

The analysis was run with Python 3.13.5 and the exact package versions pinned in `requirements.txt`.

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

## Required input files

Before running, place the two CSV inputs in `data/` using the exact file names below:

```text
data/ppcp_recovery_long_curated25.csv
data/ppcp_descriptor_table_curated25.csv
```

The required column names and data structure are documented in `data/README.md`. The scripts create all model outputs in `results/`.

## Run order

```bash
python scripts/01_run_nested_loo_benchmark.py
python scripts/03_repeated_nested_cv.py
python scripts/04_shap_rank_stability.py
```

The primary analysis uses 25 leave-one-compound-out outer folds. Each outer fold holds out one PPCP and uses five-fold `GroupKFold` for all model selection within the remaining 24 PPCPs. The repeated double-CV audit uses 10 independently shuffled grouped five-fold outer partitions, with five-fold grouped tuning inside each outer-training set.

## Scope of interpretation

The scripts implement a recovery-surface and score-optimal drying-time (`t*`) prioritization workflow for the fixed HLB-MeOH PPCP system. SHAP values are used to evaluate the reproducibility of model-attribution rankings; they are not interpreted as causal physicochemical effects.

## Data availability

This is a code-only repository. The experimental inputs and exact feature matrix are not deposited here. If the journal requires an executable FAIR archive, the two inputs or the exact feature matrix should be provided separately in the Supporting Information, a journal-hosted data repository, or an accession-controlled archive.
