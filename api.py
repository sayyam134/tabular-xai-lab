"""Local API for the fixed seed-42 benchmark."""

import logging
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from tabular_xai.artifacts import startup
from tabular_xai.attribution import background, explain
from tabular_xai.data import FEATURES
from tabular_xai.evaluation import evaluate
from tabular_xai.models import Config, predictors
from tabular_xai.sensitivity import explain_row

LIMIT = float(os.getenv("XAI_LIMIT", "10"))
if not np.isfinite(LIMIT) or LIMIT <= 0:
    raise ValueError("XAI_LIMIT must be finite and positive")
Feature = Annotated[float, Field(strict=True, ge=-LIMIT, le=LIMIT, allow_inf_nan=False)]
Model = Literal["random_forest", "pytorch_mlp", "logistic"]
Selection = Annotated[
    list[Model] | None, Query(description="Repeat models to select several classifiers.")
]


class Inputs(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [dict(zip(FEATURES, [0.95, 0.12, 1.02, 0.75, 0.42, 1.65], strict=True))]
        },
    )
    signal_a: Feature
    signal_b: Feature
    signal_c: Feature
    proxy_a: Feature
    noise_a: Feature
    noise_b: Feature

    def row(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in FEATURES])


class MaskingResult(BaseModel):
    feature: str
    original_value: float
    replacement: float
    original_probability: float
    masked_probability: float
    probability_change: float
    absolute_change: float


class Prediction(BaseModel):
    probabilities: dict[str, float]
    random_forest_probability: float | None = None
    pytorch_probability: float | None = None
    pytorch_masking: list[MaskingResult] | None = None


class Attribution(BaseModel):
    probability: float
    masking: list[MaskingResult] | None = None
    expected_probability: float | None = None
    shap: dict[str, float] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    state.models = startup()
    x, t, _, y = Config().split()
    state.metrics = evaluate(state.models, t, y)[0].to_dict("index")
    state.medians = np.median(x, axis=0)
    state.bg = background(x)
    logging.getLogger(__name__).info("Loaded classifiers %s", list(state.models))
    yield


app = FastAPI(
    title="Tabular XAI Lab",
    description="Synthetic data only. Outputs explain P(Y=1).",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    # Avoid echoing non-finite JSON values.
    return JSONResponse(
        status_code=422,
        content={"detail": [{k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()]},
    )


@app.get("/")
def index() -> dict[str, str]:
    return {
        "name": "Tabular XAI Lab",
        "docs": "/docs",
        "health": "/health",
        "purpose": "Compare synthetic binary classifiers and explanations",
    }


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "models_loaded": str(len(request.app.state.models))}


@app.get("/models")
def available(request: Request) -> list[str]:
    return list(request.app.state.models)


@app.get("/metrics")
def metrics(request: Request) -> dict[str, dict[str, float]]:
    return request.app.state.metrics


@app.get("/features")
def features(request: Request) -> dict[str, dict[str, float]]:
    return {
        k: dict(min=-LIMIT, max=LIMIT, median=v)
        for k, v in zip(FEATURES, request.app.state.medians, strict=True)
    }


@app.post("/predict", response_model_exclude_none=True)
def predict(inputs: Inputs, request: Request, models: Selection = None) -> Prediction:
    state = request.app.state
    row = inputs.row()
    pred = predictors(state.models)
    p = {k: float(pred[k](row[None])[0]) for k in models or pred}
    masks = None
    if "pytorch_mlp" in p:
        masks = explain_row({"pytorch_mlp": pred["pytorch_mlp"]}, row, state.medians)
    return Prediction(
        probabilities=p,
        random_forest_probability=p.get("random_forest"),
        pytorch_probability=p.get("pytorch_mlp"),
        pytorch_masking=masks,
    )


@app.post("/explain", response_model_exclude_none=True)
def explanations(
    inputs: Inputs,
    request: Request,
    models: Selection = None,
    method: Literal["masking", "shap", "both"] = "both",
) -> dict[str, Attribution]:
    state = request.app.state
    row = inputs.row()
    pred = predictors(state.models)
    result = {}
    for name in models or pred:
        item = Attribution(probability=float(pred[name](row[None])[0]))
        if method != "shap":
            item.masking = [
                MaskingResult(**r) for r in explain_row({name: pred[name]}, row, state.medians)
            ]
        if method != "masking":
            exp = explain(name, state.models[name], row[None], state.bg)
            item.expected_probability = float(exp.base_values[0])
            item.shap = dict(zip(FEATURES, exp.values[0].tolist(), strict=True))
        result[name] = item
    return result


@app.post("/compare")
def compare(inputs: Inputs, request: Request, models: Selection = None) -> dict[str, Attribution]:
    """Return aligned probability, SHAP and sensitivity results by model."""
    return explanations(inputs, request, models)
