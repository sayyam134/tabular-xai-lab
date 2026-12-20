import numpy as np
import pytest

from tabular_xai.artifacts import load, save
from tabular_xai.attribution import background, explain
from tabular_xai.data import FEATURES
from tabular_xai.models import Config, predictors, train
from tabular_xai.report import export, report
from tabular_xai.sensitivity import permutation_scores
from tabular_xai.study import agreement, analyze, summarize

CFG = Config(samples=400, epochs=2)


@pytest.fixture(scope="module")
def models():
    return train(CFG)


def test_preprocessing(models):
    x, t, _, _ = CFG.split()
    assert FEATURES == ("signal_a", "signal_b", "signal_c", "proxy_a", "noise_a", "noise_b")
    assert x.shape == (300, 6) and t.shape == (100, 6)
    mlp = models["pytorch_mlp"]
    assert not mlp.model.training
    np.testing.assert_allclose(mlp.scaler.mean_, x.mean(0))
    assert len(mlp.losses) == 2
    assert set(map(tuple, background(x))) <= set(map(tuple, x))
    np.testing.assert_equal(background(x), background(x))


def test_roundtrip(models, tmp_path):
    path = tmp_path / "cache"
    save(models, CFG, path)
    restored = load(CFG, path)
    x, t, _, _ = CFG.split()
    for k, p in predictors(restored).items():
        assert np.all((p(t) >= 0) & (p(t) <= 1))
        np.testing.assert_array_equal(p(t), predictors(models)[k](t))
        exp = explain(k, restored[k], t[:5], background(x))
        assert exp.values.shape == (5, 6)
        np.testing.assert_allclose(exp.base_values, p(background(x)).mean(), atol=1e-5)
        np.testing.assert_allclose(exp.base_values + exp.values.sum(1), p(t[:5]), atol=1e-5)
    with pytest.raises(ValueError):
        load(Config(), path)
    with pytest.raises(FileExistsError):
        save(models, CFG, path)


def test_matched():
    _, x, _, y = CFG.split()

    def signal(z):
        return z[:, 0]

    rows = permutation_scores({"one": signal, "two": signal}, x, y, 123, 4)
    assert rows[0]["mean_auc_drop"] > 0
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["mean_auc_drop"] == b["mean_auc_drop"]
        assert a["shuffle_sd"] == b["shuffle_sd"]
        if a["feature"] != "signal_a":
            assert a["mean_auc_drop"] == 0


def test_rank():
    v = np.arange(6)
    assert agreement(v, v[::-1]) == dict(spearman=-1, overlap=0)
    assert agreement(v, v) == dict(spearman=1, overlap=1)
    assert agreement(v, np.zeros(6))["spearman"] is None


def test_analysis(models, tmp_path):
    import pandas as pd

    tables = analyze(models, CFG, 2, 6, tmp_path)
    assert len(tables["agreement"]) == 9
    assert len(tables["robustness"]) == 18
    assert tables["robustness"].overlap.between(0, 1).all()
    assert tables["metrics"][["tn", "fp", "fn", "tp"]].sum(axis=1).eq(100).all()
    # Identical replicates have zero variation.
    tables = {
        k: pd.concat([v.assign(seed=s, design="resampled") for s in [1, 2]])
        for k, v in tables.items()
    }
    summary = summarize(tables)
    assert summary["std"].eq(0).all()
    export(tables, tmp_path)
    report(tables, tmp_path)
    assert (tmp_path / "stability.png").stat().st_size > 1000


def test_cli(tmp_path):
    import pandas as pd

    from tabular_xai.__main__ import main

    def run(action, *extra):
        return main([action, "--mode", "quick", "--out", str(tmp_path / action), *extra])

    assert pd.read_csv(run("data") / "data.csv").shape == (400, 7)
    saved = run("train") / "models"
    assert (run("evaluate", "--source", str(saved)) / "performance.png").is_file()
    with pytest.raises(SystemExit):
        run("train")
