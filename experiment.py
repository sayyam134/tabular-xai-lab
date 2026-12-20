"""Train two CPU classifiers and explain predictions on synthetic tabular data."""

import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from tabular_xai.data import FEATURES as FEATURES
from tabular_xai.data import make_data, split_data
from tabular_xai.models import fit_pair
from tabular_xai.models import predictors as as_predictors
from tabular_xai.models import train_mlp as train_mlp
from tabular_xai.sensitivity import explain_row, permutation_scores


def evaluate(y, p):
    labels = p >= 0.5
    return dict(
        roc_auc=roc_auc_score(y, p),
        accuracy=accuracy_score(y, labels),
        f1=f1_score(y, labels, zero_division=0),
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(seed, samples, epochs, repeats, example, out):
    if any(
        (out / name).exists()
        for name in ["metrics.json", "permutation_importance.csv", "local_sensitivity.csv"]
    ):
        from datetime import datetime

        out = out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        print(f"Existing outputs preserved. Writing to {out}")
    x, y = make_data(samples, seed)
    x_train, x_test, y_train, y_test = split_data(x, y, seed)
    if not 0 <= example < len(x_test):
        raise ValueError(f"example must be between 0 and {len(x_test) - 1}")
    predictors = as_predictors(fit_pair(x_train, y_train, seed, epochs))
    scores = {name: evaluate(y_test, predict(x_test)) for name, predict in predictors.items()}
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        seed=seed,
        samples=samples,
        train_rows=len(x_train),
        test_rows=len(x_test),
        epochs=epochs,
        shuffle_repeats=repeats,
        example_index=example,
        example_label=int(y_test[example]),
        device="cpu",
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=torch.__version__,
            sklearn=sklearn.__version__,
        ),
        metrics=scores,
    )
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    write_csv(
        out / "permutation_importance.csv",
        permutation_scores(predictors, x_test, y_test, seed + 1, repeats),
    )
    write_csv(
        out / "local_sensitivity.csv",
        explain_row(predictors, x_test[example], np.median(x_train, axis=0)),
    )
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--samples", type=int, default=3600)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--example", type=int, default=0, help="Position in the held-out test split")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    if not 0 <= a.seed < 2**32 - 1 or a.samples < 100 or a.epochs < 1 or a.repeats < 2:
        p.error("requires seed in [0, 2**32-2], samples >= 100, epochs >= 1, repeats >= 2")
    try:
        scores = run(a.seed, a.samples, a.epochs, a.repeats, a.example, a.out)
    except ValueError as err:
        p.error(str(err))
    print(f"{'Model':<16} {'ROC-AUC':>8} {'Accuracy':>8} {'F1':>8}")
    for model, s in scores.items():
        print(f"{model:<16} {s['roc_auc']:8.3f} {s['accuracy']:8.3f} {s['f1']:8.3f}")


if __name__ == "__main__":
    main()
