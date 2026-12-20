"""Interventional SHAP with a shared empirical training background."""

import numpy as np
import shap

from .data import FEATURES
from .models import predictors


def background(train: np.ndarray, seed: int = 42, size: int = 32) -> np.ndarray:
    return train[
        np.random.default_rng(seed).choice(len(train), min(size, len(train)), replace=False)
    ]


def explain(name: str, model, rows: np.ndarray, bg: np.ndarray) -> shap.Explanation:
    """Explain P(Y=1). Fail explicitly if reconstruction exceeds 1e-5."""
    predict = predictors({name: model})[name]
    if name == "random_forest":
        tree = shap.TreeExplainer(
            model, data=bg, feature_perturbation="interventional", model_output="probability"
        )
        result = tree(rows, check_additivity=False)
        values = result.values[:, :, 1]
        base = result.base_values[:, 1]
    else:
        masker = shap.maskers.Independent(bg, max_samples=len(bg))
        result = shap.ExactExplainer(predict, masker)(rows)
        values, base = result.values, result.base_values
    if values.shape != rows.shape or not np.allclose(
        base + values.sum(axis=1), predict(rows), atol=1e-5, rtol=0
    ):
        raise ValueError(f"{name} SHAP failed probability reconstruction")
    return shap.Explanation(values, base_values=base, data=rows, feature_names=list(FEATURES))


def plots(name: str, exp: shap.Explanation, out) -> None:
    import matplotlib.pyplot as plt

    for label, draw, item in [
        ("beeswarm", shap.plots.beeswarm, exp),
        ("global", shap.plots.bar, exp),
        ("waterfall", shap.plots.waterfall, exp[0]),
        ("dependence", shap.plots.scatter, exp[:, "signal_a"]),
    ]:
        plt.figure()
        draw(item, show=False)
        plt.savefig(out / f"{name}_{label}.png", dpi=180, bbox_inches="tight")
        plt.close("all")
