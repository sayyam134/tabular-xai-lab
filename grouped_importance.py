"""Compare individual and joint permutation on a correlated feature pair."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from experiment import FEATURES, make_data, split_data, train_mlp, write_csv

GROUPS = {
    "signal_a": ("signal_a",),
    "proxy_a": ("proxy_a",),
    "signal_a+proxy_a": ("signal_a", "proxy_a"),
    "noise_a": ("noise_a",),
}


def shuffle_columns(x, columns, order):
    """Copy selected columns from the same permuted rows without changing x."""
    altered = x.copy()
    altered[:, columns] = x[order][:, columns]
    return altered


def compare(predictors, x_test, y_test, seed, repeats):
    rng = np.random.default_rng(seed)
    baseline = {name: roc_auc_score(y_test, predict(x_test))
                for name, predict in predictors.items()}
    detail = []
    for index in range(repeats):
        order = rng.permutation(len(x_test))
        for group, features in GROUPS.items():
            changed = shuffle_columns(x_test, [FEATURES.index(f) for f in features], order)
            for name, predict in predictors.items():
                shuffled_auc = roc_auc_score(y_test, predict(changed))
                detail.append(dict(model=name, group=group, repeat=index + 1,
                                   auc_drop=float(baseline[name] - shuffled_auc)))
    summary = []
    for model in predictors:
        drops = {group: np.array([r["auc_drop"] for r in detail
                                  if r["model"] == model and r["group"] == group])
                 for group in GROUPS}
        drops["joint_minus_signal_alone"] = drops["signal_a+proxy_a"] - drops["signal_a"]
        for group, values in drops.items():
            summary.append(dict(model=model, group=group, mean_auc_drop=float(np.mean(values)),
                                shuffle_sd=float(np.std(values, ddof=1))))
    return baseline, detail, summary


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
    x, y = make_data(args.samples, args.seed)
    train_x, test_x, train_y, test_y = split_data(x, y, args.seed)
    rf = RandomForestClassifier(n_estimators=160, min_samples_leaf=4, random_state=args.seed, n_jobs=1)
    rf.fit(train_x, train_y)
    predictors = {"random_forest": lambda z: rf.predict_proba(z)[:, 1],
                  "pytorch_mlp": train_mlp(train_x, train_y, args.seed, args.epochs)}
    baseline, detail, summary = compare(predictors, test_x, test_y, args.seed + 1, args.repeats)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "per_repeat.csv", detail)
    write_csv(args.out / "summary.csv", summary)
    meta = dict(seed=args.seed, train_rows=len(train_x), test_rows=len(test_x),
                epochs=args.epochs, repeats=args.repeats, baseline_auc=baseline,
                test_signal_proxy_correlation=float(np.corrcoef(test_x[:, 0], test_x[:, 3])[0, 1]))
    (args.out / "experiment.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{'Model':<16} {'Group':<27} {'Mean AUC drop':>14}")
    for r in summary:
        print(f"{r['model']:<16} {r['group']:<27} {r['mean_auc_drop']:14.4f}")


if __name__ == "__main__":
    main()
