"""Repeat event omissions after replacing all channel names."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import score
from scripts.graph_choice import bindings, policy
from scripts.graph_extrapolation.train import execute
from scripts.graph_panel.panel import valid
from scripts.graph_release import locks, release

from . import compare, fit


def identity():
    return {
        "strategy": bindings.identity(),
        "helpers": {
            p.stem: content_hash(p.read_text())
            for p in [
                Path(__file__),
                *(Path(m.__file__) for m in (parents, score, release, compare, fit)),
            ]
        },
    }


def train_one(root: Path, tag: str, path: Path, spec: dict):
    text, rows = parents.complement(path, spec)
    altered, batch, mapping = fit.rename(text, rows)
    trained = policy.train(root, altered, batch)
    decision = bindings.review(root)
    if trained["public"] != content_hash([altered, batch]):
        raise ValueError("Changed fitting subset")
    print(tag, decision["choice"]["reason"], flush=True)
    return tag, {
        "original": spec["public"],
        "altered": trained["public"],
        "mapping": mapping,
        "choice": decision["artifact_sha256"],
    }


def issue(root, tag, path, spec, model):
    _, data, info = fit.public(path)
    events = {
        r["trajectory_id"]: inputs(r)
        for r in data
        if r["trajectory_id"] in spec["omit"]
    }
    if sorted(events) != sorted(spec["omit"]) or info["names"] != model["mapping"]:
        raise ValueError("Unmatched requests or changed names")
    rendered = bindings.predict(root, list(events.values()))
    if rendered["choice"] != model["choice"]:
        raise ValueError("Mismatched training decision")
    receipt = sealed_write(
        root / "forecast.json",
        {"ids": list(events), "requests": content_hash(events), "result": rendered},
    )
    return tag, receipt["artifact_sha256"]


def measured(
    row: dict, prediction: dict, scales: dict, key: str, names: dict | None = None
):
    a = prediction["attempts"][prediction["methods"][key]]
    if a["status"] != "forecast":
        raise ValueError("Incomplete pair of forecasts")
    if names:
        a = {**a, "predicted": {k: a["predicted"][names[k]] for k in scales}}
    return score.error(row, a, scales)["nmse"]


def contrast(root, tag, path, spec, model, prediction, oldroot, references):
    ids = spec["omit"]
    _, all_rows = release.packet(path)
    mapped = {
        r["trajectory_id"]: inputs(r)
        for r in fit.public(path)[1]
        if r["trajectory_id"] in ids
    }
    rows = {r["trajectory_id"]: r for r in all_rows if r["trajectory_id"] in ids}
    _, training = parents.complement(path, spec)
    scales = score._scales(training)
    old = sealed_read(oldroot / "issued" / tag / "curves.json")
    original = sealed_read(oldroot / tag / "choice.json")
    new = sealed_read(root / "forecast.json")
    result = new["result"]
    after = dict(zip(new["ids"], result["forecasts"], strict=True))
    if (
        sorted(ids) != sorted(after)
        or sorted(old["value"]) != sorted(ids)
        or old["value"].keys() != rows.keys()
        or references[tag] != content_hash([old["plan"], old["value"]])
        or original["public"] != spec["public"]
        or not original["training_only"]
        or new["artifact_sha256"] != prediction
        or new["requests"] != content_hash(mapped)
        or result["choice"] != model["choice"]
    ):
        raise ValueError("Mismatched event, fitted model or subsets")
    output = {}
    for k, row in rows.items():
        a = old["value"][k]
        b = after[k]
        if a["design"] != content_hash(inputs(row)) or b["design"] != content_hash(
            mapped[k]
        ):
            raise ValueError("Changed forecast information")
        v = compare.compare(a, b, model["mapping"], scales)["selected"]
        output[k] = {
            **v,
            "original_nmse": measured(row, a, scales, "selected"),
            "masked_nmse": measured(row, b, scales, "panel", model["mapping"]),
            "review_nmse": measured(row, b, scales, "selected", model["mapping"]),
        }
    return {"records": output, "reason": result["binding_review"]["reason"]}


def run(root: Path, previous: Path, paths: list[Path], workers: int = 1):
    valid(root, [previous, *paths])
    with _lock(root):
        specs = parents.manifest(paths)
        steps = [
            (root / f"task-{i:03d}" / k, p.name + "/" + k, p, s)
            for i, p in enumerate(sorted(paths))
            for k, s in sorted(specs[p.name].items())
            if s["omit"]
        ]
        code = identity()
        stamp = locks.pin(root, specs, code)
        models = execute(train_one, steps, workers)
        lock = sealed_write(root / "models.json", {"plan": stamp, "models": models})
        forecasts = execute(issue, [(*s, models[s[1]]) for s in steps], workers)
        built = sealed_write(
            root / "curves.json",
            {"training": lock["artifact_sha256"], "records": forecasts},
        )
        if identity() != code or parents.manifest(paths) != specs:
            raise ValueError("Modified splits or source")
        prior = sealed_read(previous / "issued/forecasts.json")
        scores = {
            t: contrast(r, t, p, s, models[t], forecasts[t], previous, prior["records"])
            for r, t, p, s in steps
        }
        return sealed_write(
            root / "scores.json",
            {
                "forecasts": built["artifact_sha256"],
                "comparison": prior["artifact_sha256"],
                "cases": scores,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--previous", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
