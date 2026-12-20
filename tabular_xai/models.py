from dataclasses import dataclass

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import FEATURES, make_data, split_data

BATCH_SIZE = 128
LEARNING_RATE = 0.003


@dataclass
class Neural:
    model: nn.Module
    scaler: StandardScaler
    losses: list[float]

    @torch.inference_mode()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = torch.as_tensor(self.scaler.transform(x), dtype=torch.float32)
        return torch.sigmoid(self.model(z).squeeze(-1)).numpy()


def network() -> nn.Module:
    return nn.Sequential(
        nn.Linear(len(FEATURES), 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
    )


def train_mlp(train_x: np.ndarray, train_y: np.ndarray, seed: int, epochs: int) -> Neural:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    scaler = StandardScaler().fit(train_x)
    dataset = TensorDataset(
        torch.as_tensor(scaler.transform(train_x), dtype=torch.float32),
        torch.as_tensor(train_y, dtype=torch.float32),
    )
    batches = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    model = network()
    losses = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        total = 0.0
        for xb, yb in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb).squeeze(-1), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
        losses.append(total / len(dataset))
    model.eval()

    return Neural(model, scaler, losses)


def fit_pair(x: np.ndarray, y: np.ndarray, seed: int, epochs: int) -> dict:
    forest = RandomForestClassifier(
        n_estimators=160, min_samples_leaf=4, random_state=seed, n_jobs=1
    ).fit(x, y)
    return {"random_forest": forest, "pytorch_mlp": train_mlp(x, y, seed, epochs)}


def predictors(models: dict) -> dict:
    return {
        k: v if isinstance(v, Neural) else (lambda x, m=v: m.predict_proba(x)[:, 1])
        for k, v in models.items()
    }


@dataclass(frozen=True)
class Config:
    seed: int = 42
    data_seed: int = 42
    samples: int = 3600
    epochs: int = 25

    def split(self):
        return split_data(*make_data(self.samples, self.data_seed), self.data_seed)


def train(config: Config) -> dict:
    """Fit all classifiers on precisely the same training rows."""
    x, _, y, _ = config.split()
    models = fit_pair(x, y, config.seed, config.epochs)
    models["logistic"] = LogisticRegression(max_iter=1000, random_state=config.seed).fit(x, y)
    return models
