"""Reproducible CPU experiments. Each invocation creates a new output directory."""

import argparse
import json
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .artifacts import load, manifest, save
from .data import FEATURES, make_data
from .evaluation import evaluate, figures
from .models import Config, train
from .report import export, report
from .study import analyze, study


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["data", "train", "evaluate", "explain", "experiment", "report", "all"]
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument(
        "--out", type=Path, help="New directory, defaults to runs/<action>-<UTC timestamp>"
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="Experiment directory for report, or model folder for evaluate/explain",
    )
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    out = args.out or Path("runs") / f"{args.action}-{now:%Y%m%dT%H%M%S%fZ}"
    params = tomllib.loads(Path(__file__).with_name("experiment.toml").read_text())[args.mode]
    cfg = Config(samples=params["samples"], epochs=params["epochs"])
    if args.source and args.action not in ("report", "evaluate", "explain"):
        parser.error("--source is supported by report, evaluate and explain")
    if out.exists():
        parser.error(f"Output already exists: {out}. Choose a new directory.")
    out.mkdir(parents=True)
    meta = dict(
        started=now.isoformat(),
        action=args.action,
        mode=args.mode,
        environment=manifest(cfg),
        parameters=params,
    )
    if args.action == "report":
        source = args.source or Path("results/study")
        tables = {p.stem: pd.read_csv(p) for p in source.glob("*.csv")}
        if not {"metrics", "importance", "robustness", "grouped"} <= tables.keys():
            parser.error("Report needs a completed multi-seed experiment")
        meta["source"] = str(source)
        report(tables, out)
    elif args.action in ("experiment", "all"):
        tables = study(out, **params)
        export(tables, out)
        report(tables, out)
    else:
        if args.action == "data":
            x, y = make_data(cfg.samples, cfg.data_seed)
            pd.DataFrame(x, columns=FEATURES).assign(target=y).to_csv(out / "data.csv", index=False)
        else:
            if args.source:
                models = load(cfg, args.source)
                meta["source"] = str(args.source)
            else:
                models = train(cfg)
                save(models, cfg, out / "models")
            if args.action == "evaluate":
                _, x, _, y = cfg.split()
                scores, curves = evaluate(models, x, y)
                figures(models, scores, curves, out)
                export({"metrics": scores.reset_index()}, out)
            elif args.action == "explain":
                export(analyze(models, cfg, params["repeats"], params["count"], out, True), out)
    meta["finished"] = datetime.now(timezone.utc).isoformat()
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    print(out)
    return out


if __name__ == "__main__":
    main()
