"""Train two CPU classifiers and explain predictions on synthetic tabular data."""
import argparse
import csv
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = ("signal_a", "signal_b", "signal_c", "proxy_a", "noise_a", "noise_b")


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(FEATURES)))
    a, b, c = x[:, :3].T
    x[:, 3] = a + rng.normal(0, 0.2, n)
    score = 1.4 * a + 1.7 * b * c + 0.65 * (c**2 - 1) + rng.normal(0, 0.65, n)
    return x, (score > 0).astype(np.int64)


def split_data(x, y, seed):
    return train_test_split(x, y, test_size=0.25, stratify=y, random_state=seed)


def train_mlp(train_x, train_y, seed, epochs):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scaler = StandardScaler().fit(train_x)
    dataset = TensorDataset(
        torch.as_tensor(scaler.transform(train_x), dtype=torch.float32),
        torch.as_tensor(train_y, dtype=torch.float32),
    )
    batches = DataLoader(
        dataset, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    model = nn.Sequential(
        nn.Linear(train_x.shape[1], 32), nn.ReLU(),
        nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb).squeeze(-1), yb)
            loss.backward()
            optimizer.step()
    model.eval()

    @torch.inference_mode()
    def predict(x):
        z = torch.as_tensor(scaler.transform(x), dtype=torch.float32)
        return torch.sigmoid(model(z).squeeze(-1)).numpy()

    return predict


def evaluate(y, p):
    labels = p >= 0.5
    return dict(roc_auc=roc_auc_score(y, p),
                accuracy=accuracy_score(y, labels),
                f1=f1_score(y, labels, zero_division=0))


def permutation_scores(predictors, x, y, seed, repeats):
    """Use the same shuffles for both models, one column at a time."""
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
        rows.extend(dict(model=name, feature=feature, mean_auc_drop=float(np.mean(values)),
                         shuffle_sd=float(np.std(values, ddof=1))) for name, values in drops.items())
    return rows


def explain_row(predictors, row, train_medians):
    """One-at-a-time training-median masking; a sensitivity check, not a causal claim."""
    masked = np.tile(row, (len(FEATURES), 1))
    np.fill_diagonal(masked, train_medians)
    rows = []
    for name, predict in predictors.items():
        before = float(predict(row[None, :])[0])
        for j, after in enumerate(predict(masked)):
            rows.append(dict(model=name, feature=FEATURES[j], original_value=float(row[j]),
                             replacement=float(train_medians[j]), original_probability=before,
                             masked_probability=float(after), probability_change=float(after)-before))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(seed, samples, epochs, repeats, example, out):
    x, y = make_data(samples, seed)
    x_train, x_test, y_train, y_test = split_data(x, y, seed)
    if not 0 <= example < len(x_test):
        raise ValueError(f"example must be between 0 and {len(x_test)-1}")
    rf = RandomForestClassifier(n_estimators=160, min_samples_leaf=4, random_state=seed, n_jobs=1)
    rf.fit(x_train, y_train)
    predictors = {"random_forest": lambda z: rf.predict_proba(z)[:, 1],
                  "pytorch_mlp": train_mlp(x_train, y_train, seed, epochs)}
    scores = {name: evaluate(y_test, predict(x_test)) for name, predict in predictors.items()}
    out.mkdir(parents=True, exist_ok=True)
    metadata = dict(seed=seed, samples=samples, train_rows=len(x_train), test_rows=len(x_test),
                    epochs=epochs, shuffle_repeats=repeats, example_index=example,
                    example_label=int(y_test[example]), device="cpu",
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  torch=torch.__version__, sklearn=sklearn.__version__),
                    metrics=scores)
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    write_csv(out / "permutation_importance.csv", permutation_scores(predictors, x_test, y_test, seed+1, repeats))
    write_csv(out / "local_sensitivity.csv", explain_row(predictors, x_test[example], np.median(x_train, axis=0)))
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
    if not 0 <= a.seed < 2**32-1 or a.samples < 100 or a.epochs < 1 or a.repeats < 2:
        p.error("requires seed in [0, 2**32-2], samples >= 100, epochs >= 1, repeats >= 2")
    try:
        scores = run(a.seed, a.samples, a.epochs, a.repeats, a.example, a.out)
    except ValueError as err:
        p.error(str(err))
    print(f"{'Model':<16} {'ROC-AUC':>8} {'Accuracy':>8} {'F1':>8}")
    for model, s in scores.items():
        print(f"{model:<16} {s['roc_auc']:8.3f} {s['accuracy']:8.3f} {s['f1']:8.3f}")
    print(f"Results written to {a.out}")


if __name__ == "__main__":
    main()
