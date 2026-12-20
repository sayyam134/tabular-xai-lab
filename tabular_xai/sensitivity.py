import numpy as np
from sklearn.metrics import roc_auc_score

from .data import FEATURES


def permutation_scores(
    predictors: dict, x: np.ndarray, y: np.ndarray, seed: int, repeats: int
) -> list[dict]:
    """Use the same shuffles for all models, one column at a time."""
    rng = np.random.default_rng(seed)
    baselines = {name: roc_auc_score(y, predict(x)) for name, predict in predictors.items()}
    rows = []
    for j, feature in enumerate(FEATURES):
        drops = {name: [] for name in predictors}
        for _ in range(repeats):
            altered = x.copy()
            altered[:, j] = rng.permutation(x[:, j])
            for name, predict in predictors.items():
                drops[name].append(baselines[name] - roc_auc_score(y, predict(altered)))
        rows.extend(
            dict(
                model=name,
                feature=feature,
                mean_auc_drop=float(np.mean(values)),
                shuffle_sd=float(np.std(values, ddof=1)),
            )
            for name, values in drops.items()
        )
    return rows


def explain_row(predictors: dict, row: np.ndarray, train_medians: np.ndarray) -> list[dict]:
    """One-at-a-time training-median masking; a sensitivity check, not a causal claim."""
    masked = np.tile(row, (len(FEATURES), 1))
    np.fill_diagonal(masked, train_medians)
    rows = []
    for name, predict in predictors.items():
        before = float(predict(row[None, :])[0])
        for j, after in enumerate(predict(masked)):
            rows.append(
                dict(
                    model=name,
                    feature=FEATURES[j],
                    original_value=float(row[j]),
                    replacement=float(train_medians[j]),
                    original_probability=before,
                    masked_probability=float(after),
                    probability_change=float(after) - before,
                    absolute_change=abs(float(after) - before),
                )
            )
    return rows


GROUPS = {
    "signal_a": ("signal_a",),
    "proxy_a": ("proxy_a",),
    "signal_a+proxy_a": ("signal_a", "proxy_a"),
    "noise_a": ("noise_a",),
}


def shuffle_columns(x: np.ndarray, columns: list[int], order: np.ndarray) -> np.ndarray:
    """Copy selected columns from the same permuted rows without changing x."""
    altered = x.copy()
    altered[:, columns] = x[order][:, columns]
    return altered


def compare(
    predictors: dict, x_test: np.ndarray, y_test: np.ndarray, seed: int, repeats: int
) -> tuple[dict, list, list]:
    rng = np.random.default_rng(seed)
    baseline = {
        name: roc_auc_score(y_test, predict(x_test)) for name, predict in predictors.items()
    }
    detail = []
    for index in range(repeats):
        order = rng.permutation(len(x_test))
        for group, features in GROUPS.items():
            changed = shuffle_columns(x_test, [FEATURES.index(f) for f in features], order)
            for name, predict in predictors.items():
                shuffled_auc = roc_auc_score(y_test, predict(changed))
                detail.append(
                    dict(
                        model=name,
                        group=group,
                        repeat=index + 1,
                        auc_drop=float(baseline[name] - shuffled_auc),
                    )
                )
    summary = []
    for model in predictors:
        drops = {
            group: np.array(
                [r["auc_drop"] for r in detail if r["model"] == model and r["group"] == group]
            )
            for group in GROUPS
        }
        drops["joint_minus_signal_alone"] = drops["signal_a+proxy_a"] - drops["signal_a"]
        for group, values in drops.items():
            summary.append(
                dict(
                    model=model,
                    group=group,
                    mean_auc_drop=float(np.mean(values)),
                    shuffle_sd=float(np.std(values, ddof=1)),
                )
            )
    return baseline, detail, summary
