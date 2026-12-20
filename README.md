# Tabular XAI Lab

**Can two accurate classifiers rely on different inputs?** In this controlled synthetic experiment, a random forest and a PyTorch MLP agreed on the three most important features by permutation in all five runs. They differed in how much information a correlated proxy could hide. Shuffling the proxy together with the signal increased the forest’s ROC-AUC loss by **0.1811** on average, compared with **0.0386** for the MLP.

![Dashboard showing five-seed scores and paired AUC drops](docs/dashboard.png)

This independent research demonstration uses six synthetic variables. There are no patient records, clinical claims or institutional affiliations. The questions are whether predictive performance tracks feature reliance, whether SHAP and permutation ranks agree, and whether explanations change between seeds or under small perturbations. Independent noise features serve as controls.

## Run locally

Use native arm64 Python 3.12 on Apple Silicon. The reference runs used macOS, Python 3.12.16 and CPU inference. From the repository root, use the existing Conda environment as follows.

```sh
conda activate tabular-xai-py312
python -m pip install -r requirements-dev.txt
python -m pip check
python -m tabular_xai all --mode quick
python -m streamlit run dashboard/app.py
```

For a fresh Conda setup, run `conda env create -f environment.yml` first if the environment does not already exist. Without Conda, use `python3.12 -m venv .env312`, activate with `source .env312/bin/activate` and install the same requirements. Avoid the old Python 3.14 environment. The editable install includes the package and its pinned runtime dependencies. No dataset download or GPU is required.

The [dashboard](http://127.0.0.1:8501) combines saved study tables with live seed-42 performance and predictions. Open Local Explainability, adjust the sliders for A or enter values for B, choose a model and compare its signed masking changes and probability waterfalls. Reset restores the API example and rounded training medians. [View the controls](docs/local.png).

## Reproduce the research

```sh
python -m tabular_xai data
python -m tabular_xai train --out runs/my-fit
python -m tabular_xai evaluate --source runs/my-fit/models
python -m tabular_xai explain --source runs/my-fit/models
python -m tabular_xai experiment --mode full --out runs/my-study
python -m tabular_xai report --source runs/my-study
```

Use new output names on subsequent runs or omit `--out` for timestamped directories. Single-run commands use seed 42 and train if no model source is supplied. Use the same mode when reloading. The report command defaults to the bundled study. Both `all` and `experiment` run generation, training, evaluation, explanations and reporting. [Configuration](tabular_xai/experiment.toml) defines full (default, five seeds, 3,600 rows, 25 epochs, 12 shuffles, 100 explained rows) and quick (two seeds, 400 rows, two epochs, two shuffles, eight explained rows). Quick mode tests execution only.

The original two-model commands still work. If files already exist the scripts put the new results in a timestamped subdirectory.

```sh
python experiment.py --out runs/reference
python grouped_importance.py --seed 17 --out runs/grouped-17
```

## Results

Means across five datasets, each with 2,700 training and 900 test rows. SD is across seeds. Lower Brier scores indicate smaller squared probability errors.

| Classifier | ROC-AUC ± SD | Accuracy | Precision | Recall | F1 | Average precision | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Forest | 0.9449 ± 0.0053 | 0.8731 | 0.8713 | 0.8484 | 0.8595 | 0.9350 | 0.0963 |
| MLP | 0.9690 ± 0.0058 | 0.9009 | 0.8854 | 0.9004 | 0.8925 | 0.9652 | 0.0703 |
| Logistic | 0.8166 ± 0.0124 | 0.7453 | 0.7390 | 0.6857 | 0.7112 | 0.8096 | 0.1727 |

![Mean feature ranks, paired shuffle losses and local changes](results/study/stability.png)

The MLP had the highest observed mean AUC. The linear baseline lacks the product and quadratic terms in the generator. Rankings were method-dependent. For the forest, SHAP and permutation shared two of the top three features on average. A weak global signal can still matter locally. Masking noise_b on the first seed-42 test row raised the forest probability by 5.73 percentage points.

[Performance panels](results/study/performance.png) · [MLP loss](results/study/loss.png) · [Forest beeswarm](results/study/random_forest_beeswarm.png) · [MLP waterfall](results/study/pytorch_mlp_waterfall.png) · [Full results and interpretation](docs/results.md)

## Local API

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal, run the following from the repository root.

```sh
curl http://127.0.0.1:8000/health
curl -H 'Content-Type: application/json' -d @sample.json http://127.0.0.1:8000/predict
curl -H 'Content-Type: application/json' -d @sample.json 'http://127.0.0.1:8000/explain?models=pytorch_mlp&method=shap'
curl -H 'Content-Type: application/json' -d @sample.json 'http://127.0.0.1:8000/compare?models=random_forest&models=logistic'
```

[Sample body](sample.json) and the measured probabilities excerpt from the default response follow.

```json
{"signal_a":0.95,"signal_b":0.12,"signal_c":1.02,"proxy_a":0.75,"noise_a":0.42,"noise_b":1.65}
```
```json
{"probabilities":{"random_forest":0.9016865686396937,"pytorch_mlp":0.9732922315597534,"logistic":0.7646989443826474}}
```

The default response also contains random_forest_probability, pytorch_probability and pytorch_masking. Repeat the models query parameter to select classifiers. The explain endpoint accepts masking, shap or both. GET routes include /, /health, /models, /metrics and /features. [OpenAPI examples](http://127.0.0.1:8000/docs) describe the schemas. Six finite numeric fields are required. Strings, extra fields and values outside ±10 return 422. Set XAI_LIMIT before startup to change the symmetric bound.

Startup loads compatible local artifacts from `artifacts/default` or trains once per process if unavailable. Keep this directory private and locally generated. Never import downloaded model files. The first exact SHAP call can take longer while Numba compiles.

## Architecture and tests

```mermaid
flowchart LR
  D[NumPy generator] --> S[Stratified split]
  S --> T[Training rows]
  T --> M[Forest / PyTorch / logistic]
  T --> B[Medians and SHAP background]
  S --> H[Held-out rows]
  M --> E[Evaluation and XAI]
  B --> E
  H --> E
  E --> R[CSV / JSON / PNG]
  M --> A[Local artifacts]
  A --> F[FastAPI]
  A --> U[Streamlit and Plotly]
  R --> U
```

- `tabular_xai/` contains the CLI, scikit-learn and Torch training, SHAP, sensitivity experiments, persistence and reporting.
- `api.py`, `sample.json` and `dashboard/app.py` provide the interfaces.
- `results/` preserves the original Linux reference. `results/study/` contains the Mac tables and figures. Local runs and weights are ignored by Git.
- `test_*.py`, `tests/` and `.github/workflows/tests.yml` cover compatibility, research logic, UI and HTTP behavior.

```sh
ruff check .
ruff format --check .
python -m pytest -q --cov=tabular_xai --cov=api --cov-fail-under=80
```

Five seeds cannot establish general superiority. Marginal perturbations can break dependencies, and feature attribution does not establish causation. Useful next experiments include conditional resampling, varying proxy strength and estimating background-sampling variability.

[Methodology](docs/methodology.md) · [Limitations](docs/limitations.md) · [Architecture](docs/architecture.md) · [Interview guide](docs/interview-preparation.md) · [Verification log](PROJECT_STATUS.md)

## References

- Lundberg and Lee (2017), [A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874).
- SHAP documentation for [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) and [ExactExplainer](https://shap.readthedocs.io/en/latest/generated/shap.ExactExplainer.html).
- scikit-learn, [Permutation importance with correlated features](https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html).
- PyTorch, [BCEWithLogitsLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.BCEWithLogitsLoss.html).
