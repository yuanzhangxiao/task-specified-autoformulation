"""Audit a training-locked diagnostic on the pre-existing development panel."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import search
from scripts.latent_predictions import (
    composition,
    evaluate,
    forecast,
    selection,
    signatures,
)

from . import catalog, evidence, issue


def delta(control: dict, other: dict) -> dict:
    """Lower NMSE wins. Keep the historical practical band as a secondary measure."""
    if any(v["warnings"] or v["nmse"] is None for v in (control, other)):
        return {"status": "unscored"}
    a, b = control["nmse"], other["nmse"]

    def classify(tol):
        return "tie" if abs(a - b) <= tol else "lower" if a > b else "higher"

    band = search.band(a, b)
    return {
        "status": classify(1e-12),
        "practical": classify(band),
        "band": band,
        "base": a,
        "value": b,
        "difference": b - a,
    }


def compare(metrics: dict, first: str | None, last: str | None) -> dict:
    if not (first and last):
        return {"status": "unavailable"}
    return delta(metrics[first], metrics[last])


def load(folder: Path, prev: Path, issued: str, previous_forecast: str):
    """Predictions and all fitted parameters are verified before reading outcomes."""
    decisions, data, new = issue.read(folder, prev, issued)
    first, method, links, _, _, _, models, tr_idx, tr_pub, tr_obs = data
    prior, index, pub, routes, held = forecast.read(prev, previous_forecast, method)
    if prior != first["prior"] or routes != links:
        raise ValueError("Validation forecasts cover a different cohort")
    fourth = composition.read(
        prev, decisions["combo"], prior, links, index[ids.DIGEST]
    )["val"]
    forecasts = {
        k: {
            n: held[k]["models"][n]
            for n in signatures.OPERATORS
            if n != composition.FAMILY
        }
        | {composition.FAMILY: fourth[k]}
        | new[k]
        for k in links
    }
    val_obs = evaluate.observations(method, "val", index, pub)
    sources = {"train": (tr_pub, models, tr_obs), "val": (pub, forecasts, val_obs)}
    return decisions, method, links, sources, [tr_idx[ids.DIGEST], index[ids.DIGEST]]


def replay(link: dict, task: dict, plan: dict, available: dict) -> dict:
    obs = {}
    tests = {k: {} for k in plan["tests"]}
    selected = plan["selected"]
    baseline = selected[catalog.BASE]
    comparisons = {}
    for split, (public, models, rows) in available.items():
        context = selection.make_menu(link, task, public)
        scores = {
            k: evaluate.forecasts(task, v["fitted"], rows) for k, v in models.items()
        }
        if split == "train" and scores != plan["metrics"]:
            raise ValueError("Training scores changed")
        obs[split] = scores
        comparisons[split] = {
            k: compare(scores, baseline, n) for k, n in selected.items()
        }
        for label, spec in plan["tests"].items():
            recorded = evidence.observe(
                context, label, spec, models, rows, link["role"]["recipient"]
            )
            if (
                split == "train"
                and not spec["issue"]
                and (
                    recorded["higher"] != spec["higher"]
                    or abs(recorded["separation"] - spec["margin"]) > 1e-9
                )
            ):
                raise ValueError("Different training measurement")
            tests[label][split] = recorded
    return {
        "metrics": obs,
        "comparisons": comparisons,
        "tests": tests,
        "extra": bool(link["extra"]),
        "selected": selected,
    }


def run(folder: Path, prev: Path, issued: str, previous_forecast: str) -> str:
    plan, method, links, sources, inputs = load(folder, prev, issued, previous_forecast)
    results = {}
    for k, r in links.items():
        task = method["tasks"][r["case"]]
        panel = {s: (p, v[k], rows[r["case"]]) for s, (p, v, rows) in sources.items()}
        results[k] = replay(r, task, plan["rows"][k], panel)
    with _lock(folder):
        return ids.write(
            folder / "scores.json",
            {
                "issued": issued,
                "previous_forecast": previous_forecast,
                "decisions": plan[ids.DIGEST],
                "inputs": inputs,
                "source": ids.sha(Path(__file__)),
                "rows": results,
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("issued")
    cli.add_argument("old_issued")
    a = cli.parse_args()
    print(run(a.folder, a.previous, a.issued, a.old_issued))
