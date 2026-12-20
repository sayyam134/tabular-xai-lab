import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app

SAMPLE = json.loads(Path("sample.json").read_text())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    "route", ["/", "/health", "/features", "/metrics", "/models", "/openapi.json"]
)
def test_read(client, route):
    response = client.get(route)
    assert response.status_code == 200 and response.json()


def test_reference(client):
    body = client.post("/predict", json=SAMPLE).json()
    assert body["random_forest_probability"] == pytest.approx(0.90168657, abs=0.025)
    assert body["pytorch_probability"] == pytest.approx(0.97329223, abs=0.005)
    assert [r["probability_change"] for r in body["pytorch_masking"]] == pytest.approx(
        [-0.140022, -0.011628, -0.183023, -0.042457, 0.003635, 0.015225], abs=0.005
    )
    assert list(client.post("/predict?models=logistic", json=SAMPLE).json()["probabilities"]) == [
        "logistic"
    ]


def test_explain(client):
    results = client.post("/compare", json=SAMPLE).json()
    assert len(results) == 3
    for item in results.values():
        assert item["expected_probability"] + sum(item["shap"].values()) == pytest.approx(
            item["probability"], abs=1e-5
        )
        for mask in item["masking"]:
            assert mask["absolute_change"] == abs(
                mask["masked_probability"] - mask["original_probability"]
            )
    r = client.post("/explain?models=logistic&models=pytorch_mlp&method=shap", json=SAMPLE).json()
    assert len(r) == 2 and "masking" not in r["logistic"]
    assert client.post("/predict?models=unknown", json=SAMPLE).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {},
        dict(SAMPLE, extra=1),
        *[
            dict(SAMPLE, signal_a=v)
            for v in ["1", False, None, 11, -11, float("nan"), float("inf"), float("-inf")]
        ],
    ],
)
def test_reject(client, payload):
    response = client.post(
        "/predict", content=json.dumps(payload), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422 and response.json()["detail"]
