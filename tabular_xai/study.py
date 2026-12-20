"""Matched experiments varying either training alone or the entire sample."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .artifacts import save
from .attribution import background, explain, plots
from .data import FEATURES
from .evaluation import evaluate, figures
from .models import Config, predictors, train
from .sensitivity import compare, explain_row, permutation_scores


def agreement(a: np.ndarray, b: np.ndarray, k: int = 3) -> dict:
    """Average ranks for Spearman, feature order breaks top-k ties."""
    x, y = rankdata(a), rankdata(b)
    rho = float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else None

    def top(z):
        return set(np.argsort(-np.asarray(z), kind="stable")[:k])

    return dict(spearman=rho, overlap=len(top(a) & top(b)) / k)


def robustness(rows: np.ndarray, p: np.ndarray, values: np.ndarray) -> list:
    """The second half contains one matched perturbation per original."""
    n = len(rows) // 2
    records = []
    for i in range(n):
        a, b = values[i], values[i + n]
        records.append(
            dict(
                row=i,
                delta_p=abs(float(p[i + n]) - float(p[i])),
                attribution_mae=np.abs(a - b).mean(),
                **agreement(abs(a), abs(b)),
            )
        )
    return records


def analyze(
    models: dict, cfg: Config, repeats: int, count: int, out: Path, render: bool = False
) -> dict:
    x, t, _, y = cfg.split()
    pred = predictors(models)
    scores, curves = evaluate(models, t, y)
    if render:
        figures(models, scores, curves, out)
    seed = cfg.data_seed + 1
    _, detail, groups = compare(pred, t, y, seed, repeats)
    perm = pd.DataFrame(permutation_scores(pred, t, y, seed, repeats))
    rows = t[:count]
    altered = rows + np.random.default_rng(seed + 1).normal(size=rows.shape) * 0.05 * x.std(0)
    both = np.vstack([rows, altered])
    bg = background(x, cfg.data_seed)
    importance, local, changes, noise = [], [], [], []
    vectors = {}
    for name, model in models.items():
        exp = explain(name, model, both, bg)
        p = pred[name](both)
        if render:
            plots(name, exp[:count], out)
        for r in robustness(both, p, exp.values):
            changes.append(dict(model=name, **r))
        for i, row in enumerate(exp.values):
            local.append(
                dict(
                    model=name,
                    row=i % count,
                    perturbed=i >= count,
                    expected=exp.base_values[i],
                    probability=p[i],
                    **dict(zip(FEATURES, row, strict=True)),
                )
            )
        for j in [4, 5]:
            noise.append(
                dict(
                    model=name,
                    feature=FEATURES[j],
                    fraction_ge_005=np.mean(abs(exp.values[:count, j]) >= 0.05),
                )
            )
        vectors[name, "SHAP"] = abs(exp.values[:count]).mean(0)
        vectors[name, "Permutation"] = perm.loc[perm.model == name, "mean_auc_drop"].to_numpy()
    for (model, method), v in vectors.items():
        for f, value, rank in zip(FEATURES, v, rankdata(-v), strict=True):
            importance.append(dict(model=model, method=method, feature=f, value=value, rank=rank))
    pairs = [
        dict(
            left_model=a,
            left_method=b,
            right_model=c,
            right_method=d,
            **agreement(vectors[a, b], vectors[c, d]),
        )
        for (a, b), (c, d) in combinations(vectors, 2)
        if a == c or b == d
    ]
    return {
        k: pd.DataFrame(v)
        for k, v in dict(
            metrics=scores.reset_index(),
            permutation=perm,
            grouped=groups,
            shuffles=detail,
            importance=importance,
            agreement=pairs,
            robustness=changes,
            noise=noise,
            shap=local,
            masking=explain_row(pred, t[0], np.median(x, axis=0)),
        ).items()
    }


def summarize(tables: dict) -> pd.DataFrame:
    frames = []
    for table, keys, values in [
        (
            "metrics",
            [],
            ["roc_auc", "accuracy", "precision", "recall", "f1", "average_precision", "brier"],
        ),
        ("importance", ["feature", "method"], ["value", "rank"]),
        ("grouped", ["group"], ["mean_auc_drop"]),
        ("noise", ["feature"], ["fraction_ge_005"]),
        ("robustness", [], ["delta_p", "attribution_mae", "spearman", "overlap"]),
    ]:
        frame = tables[table]
        idx = ["design", "model", *keys]
        for value in values:
            means = frame.groupby(idx + ["seed"])[value].mean()
            summary = means.groupby(level=idx).agg(["mean", "std", "count"]).reset_index()
            summary["measure"] = table + "." + value
            frames.append(summary)
    return pd.concat(frames, ignore_index=True)


def study(out: Path, seeds: list[int], samples: int, epochs: int, repeats: int, count: int) -> dict:
    records = []
    for seed in seeds:
        for data_seed in sorted({42, seed}):
            cfg = Config(seed, data_seed, samples, epochs)
            print(cfg, flush=True)
            models = train(cfg)
            save(models, cfg, out / f"models-{seed}-{data_seed}")
            result = analyze(models, cfg, repeats, count, out, seed == data_seed == 42)
            for design, source in [("training", 42), ("resampled", seed)]:
                if source == data_seed:
                    records.append(
                        {
                            k: v.assign(seed=seed, data_seed=data_seed, design=design)
                            for k, v in result.items()
                        }
                    )
    tables = {k: pd.concat([r[k] for r in records], ignore_index=True) for k in records[0]}
    tables["summary"] = summarize(tables)
    return tables
