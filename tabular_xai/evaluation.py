"""Held-out probability evaluation, with a fixed 0.5 decision threshold."""

import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.calibration import calibration_curve

from .models import predictors


def evaluate(models: dict, x: np.ndarray, y: np.ndarray) -> tuple[pd.DataFrame, dict]:
    scores, curves = {}, {}
    for name, fn in predictors(models).items():
        p = fn(x)
        labels = p >= 0.5
        tn, fp, fn_count, tp = m.confusion_matrix(y, labels, labels=[0, 1]).ravel()
        scores[name] = dict(
            roc_auc=m.roc_auc_score(y, p),
            accuracy=m.accuracy_score(y, labels),
            precision=m.precision_score(y, labels, zero_division=0),
            recall=m.recall_score(y, labels),
            f1=m.f1_score(y, labels, zero_division=0),
            average_precision=m.average_precision_score(y, p),
            brier=m.brier_score_loss(y, p),
            tn=tn,
            fp=fp,
            fn=fn_count,
            tp=tp,
        )
        precision, recall, _ = m.precision_recall_curve(y, p)
        fraction, mean = calibration_curve(y, p, n_bins=10)
        curves[name] = {
            "ROC": m.roc_curve(y, p)[:2],
            "Precision–recall": (recall, precision),
            "Calibration": (mean, fraction),
        }
    return pd.DataFrame(scores).T.rename_axis("model"), curves


def figures(models: dict, scores: pd.DataFrame, curves: dict, out) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, title, x, y in zip(
        axes[0],
        ["ROC", "Precision–recall", "Calibration"],
        ["False positive rate", "Recall", "Mean prediction"],
        ["True positive rate", "Precision", "Observed fraction"],
        strict=True,
    ):
        for name, values in curves.items():
            ax.plot(*values[title], label=name)
        if title != "Precision–recall":
            ax.plot([0, 1], [0, 1], "k:", alpha=0.5)
        ax.set(title=title, xlabel=x, ylabel=y)
    axes[0, 0].legend()
    for ax, (name, row) in zip(axes[1], scores.iterrows(), strict=True):
        m.ConfusionMatrixDisplay(
            row[["tn", "fp", "fn", "tp"]].to_numpy(dtype=int).reshape(2, 2)
        ).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.savefig(out / "performance.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots()
    losses = models["pytorch_mlp"].losses
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set(xlabel="Epoch", ylabel="Mean training BCE", title="PyTorch MLP")
    fig.savefig(out / "loss.png", dpi=200)
    plt.close(fig)
