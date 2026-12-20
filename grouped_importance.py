"""Compare individual and joint permutation on a correlated feature pair."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiment import make_data, split_data, write_csv
from tabular_xai.models import fit_pair
from tabular_xai.models import predictors as as_predictors
from tabular_xai.sensitivity import GROUPS as GROUPS
from tabular_xai.sensitivity import compare
from tabular_xai.sensitivity import shuffle_columns as shuffle_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=3600)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("results/grouped"))
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 - 1 or args.samples < 100 or args.epochs < 1 or args.repeats < 2:
        parser.error("requires seed in [0, 2**32-2], samples >= 100, epochs >= 1, repeats >= 2")
    if any(
        (args.out / name).exists() for name in ["experiment.json", "per_repeat.csv", "summary.csv"]
    ):
        from datetime import datetime

        args.out = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        print(f"Existing outputs preserved. Writing to {args.out}")
    x, y = make_data(args.samples, args.seed)
    train_x, test_x, train_y, test_y = split_data(x, y, args.seed)
    predictors = as_predictors(fit_pair(train_x, train_y, args.seed, args.epochs))
    baseline, detail, summary = compare(predictors, test_x, test_y, args.seed + 1, args.repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_repeat.csv", detail)
    write_csv(args.out / "summary.csv", summary)
    meta = dict(
        seed=args.seed,
        train_rows=len(train_x),
        test_rows=len(test_x),
        epochs=args.epochs,
        repeats=args.repeats,
        baseline_auc=baseline,
        test_signal_proxy_correlation=float(np.corrcoef(test_x[:, 0], test_x[:, 3])[0, 1]),
    )
    (args.out / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{'Model':<16} {'Group':<27} {'Mean AUC drop':>14}")
    for r in summary:
        print(f"{r['model']:<16} {r['group']:<27} {r['mean_auc_drop']:14.4f}")


if __name__ == "__main__":
    main()
