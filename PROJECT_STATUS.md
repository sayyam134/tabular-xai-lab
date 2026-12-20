# Verification log
## 1 · Baseline
Darwin arm64, Conda tabular-xai-py312, Python 3.12.16. pip check clean. All six unittest cases passed before edits. Reviewed both scripts, tests, outputs and untracked api.py. Identical RF/MLP settings duplicated three times, proper training-only scaling, matched seeds. Missing request file and discovery routes added. Original validation allowed numeric strings. README described only Linux and omitted API. Retain results/ and runs/grouped-17.

## 2 · Shared package
Extracted data, models and sensitivity logic. All six tests passed again. Seed 17 grouped summary identical by diff. Dependencies resolved before installation and passed pip check.

## 3 · Evaluation
Trained and reloaded three classifiers, rendered performance and loss panels. Mac forest AUC 0.949390 vs archived Linux 0.949534. MLP 0.971700, logistic 0.818155.

## 4 · Explanations
Generated 12 SHAP plots. On 12 test rows maximum probability residuals were 2.51e-8 (forest), 1.35e-7 (MLP) and 6.67e-16 (linear). Exact equality between fresh and reloaded forest predictions rules out serialization as cause of Linux difference.

## 5 · Study
Two-seed smoke study completed, including both designs, ranks, paired drops and local SHAP perturbations. Full run started under runs/full-study. Seed 42 shared across designs.

## 6 · HTTP service
TestClient returned 200 on all eight endpoints. Sample RF 0.9016865686396937 and MLP 0.9732922315597534 match baseline. Shared startup cache and filtered validation errors.

## 7 · Dashboard
Streamlit AppTest exercised all seven pages, both local editors, reset and alternate stability controls. Study tables and figures preserved in results/study. Full study finished all nine unique fits per model.

## 8 · Quality checks
30 tests passed at 89% package/API coverage before adding CLI. Ruff lint and format passed. Fresh temporary 3.12 install and pip check passed. Chrome loaded all pages and downloaded agreement.csv. One Starlette/AnyIO deprecation warning.

## 9 · Reproducibility
Python 3.12 fresh environment installed requirements-dev.txt and passed pip check, 31 tests and 91.57% coverage. Verified quick all, report, explain, data, train and evaluate. Live loopback Uvicorn /predict and /compare returned 200. Clean CLI outputs use new directories. Full replication in runs/verified-full.

## 10 · Final review
README, five docs, real Chrome captures and generated study outputs included. Verified the full CLI replication against the first full run with byte comparisons of all 11 CSVs. Conda final suite passed 31 tests at 91.60% package/API coverage. Ruff check and format check passed. A Starlette TestClient dependency raises an AnyIO deprecation warning. Hosted GitHub Actions and Linux were not run. No publication or external submission.

Recheck with `python -m pytest -q --cov=tabular_xai --cov=api`, `python -m tabular_xai all --mode quick` or `python -m tabular_xai experiment --mode full`. Local weights live in ignored artifacts/ and runs/. See README for the service commands.
