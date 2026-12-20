"""Portable results and comparisons from observed data."""

import json
from pathlib import Path


def export(tables: dict, out: Path) -> None:
    for key, df in tables.items():
        df.to_csv(out / f"{key}.csv", index=False)
    (out / "results.json").write_text(
        json.dumps(
            {
                k: json.loads(v.to_json(orient="records", double_precision=15))
                for k, v in tables.items()
            }
        )
    )


def findings(tables: dict) -> str:
    metrics = tables["metrics"].query("design=='resampled'")
    groups = tables["grouped"].query("design=='resampled' and group=='joint_minus_signal_alone'")
    lines = [
        f"Across {metrics.seed.nunique()} resampled seeds, mean held-out ROC-AUC and extra AUC loss from shuffling the proxy with the signal were"
    ]
    for name, frame in metrics.groupby("model"):
        extra = groups[groups.model == name].mean_auc_drop.mean()
        lines.append(
            f"- **{name}** scored {frame.roc_auc.mean():.4f} (SD {frame.roc_auc.std():.4f}) with a paired difference of {extra:+.4f}."
        )
    return "\n\n".join(lines)


def report(tables: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    (out / "report.md").write_text("# Matched experiment\n\n" + findings(tables) + "\n")
    imp = tables["importance"].query("design=='resampled'")
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for ax, (method, data) in zip(axes[0], imp.groupby("method"), strict=True):
        by = data.groupby(["feature", "model"])["rank"]
        by.mean().unstack().plot.barh(xerr=by.std().unstack(), ax=ax, legend=False)
        ax.set(xlabel="Mean rank ± seed SD (1 is highest)", title=method, ylabel="")
    groups = tables["grouped"].query("design=='resampled'")
    by = groups.groupby(["group", "model"]).mean_auc_drop
    by.mean().unstack().plot.barh(xerr=by.std().unstack(), ax=axes[1, 0], legend=False)
    axes[1, 0].set(xlabel="AUC drop ± seed SD", ylabel="", title="Paired shuffles")
    robust = tables["robustness"].query("design=='resampled'")
    for name, data in robust.groupby("model"):
        axes[1, 1].scatter(data.delta_p, data.attribution_mae, alpha=0.4, s=13, label=name)
    axes[1, 1].set(
        xlabel="Absolute probability change",
        ylabel="Mean absolute SHAP change",
        title="Local perturbations",
    )
    axes[1, 1].legend()
    fig.savefig(out / "stability.png", dpi=190)
    plt.close(fig)
