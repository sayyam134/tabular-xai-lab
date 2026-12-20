"""Local model cache. Never accept model paths from HTTP clients."""

import json
import logging
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import skops.io as sio
import torch

from .data import FEATURES
from .models import BATCH_SIZE, LEARNING_RATE, Config, Neural, network, train


def manifest(cfg: Config) -> dict:
    packages = [
        "numpy",
        "scipy",
        "pandas",
        "torch",
        "scikit-learn",
        "shap",
        "skops",
        "matplotlib",
        "fastapi",
        "streamlit",
        "plotly",
    ]
    return dict(
        schema=1,
        config=asdict(cfg),
        features=list(FEATURES),
        python=platform.python_version(),
        platform=platform.system() + " " + platform.machine(),
        device="cpu",
        versions={p: version(p) for p in packages},
    )


def save(models: dict, cfg: Config, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False)
    mlp = models["pytorch_mlp"]
    sio.dump((models["random_forest"], models["logistic"], mlp.scaler), path / "estimators.skops")
    torch.save(mlp.model.state_dict(), path / "weights.pt")
    info = manifest(cfg)
    info.update(
        losses=mlp.losses,
        forest=models["random_forest"].get_params(),
        logistic=models["logistic"].get_params(),
        network=str(mlp.model),
        optimizer="AdamW",
        lr=LEARNING_RATE,
        batch_size=BATCH_SIZE,
    )
    (path / "metadata.json").write_text(json.dumps(info, indent=2))


def load(cfg: Config, path: Path) -> dict:
    info = json.loads((path / "metadata.json").read_text())
    if any(info.get(k) != v for k, v in manifest(cfg).items()):
        raise ValueError("Incompatible model cache")
    forest, linear, scaler = sio.load(path / "estimators.skops", trusted=[])
    net = network()
    net.load_state_dict(torch.load(path / "weights.pt", weights_only=True, map_location="cpu"))
    return dict(
        random_forest=forest,
        pytorch_mlp=Neural(net.eval(), scaler, info["losses"]),
        logistic=linear,
    )


def startup(path: Path = Path("artifacts/default")) -> dict:
    cfg = Config()
    if path.exists():
        try:
            return load(cfg, path)
        except (ValueError, FileNotFoundError):
            logging.getLogger(__name__).warning("Incompatible cache, leaving files untouched")
    logging.getLogger(__name__).warning("Training seed 42 models on CPU at startup")
    models = train(cfg)
    if not path.exists():
        save(models, cfg, path)
    return models
