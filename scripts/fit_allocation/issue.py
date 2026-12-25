"""Seal every forecast with command histories only. No ranking or model changes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import fit
from scripts.transfer_hybrid import records as r

from . import study


def model(row: dict, pick: dict):
    return pick | {k: row[k] for k in ("variance", "constant", "scale")}


def predict(row: dict, command: r.Request):
    """When predictors coincide, issue their common trajectory once."""
    values = {}
    issues = {}
    for key, w in sorted(row["models"].items()):
        pred, errors = fit.rollout(model(row, w), command.x)
        if pred.shape != command.x.shape[:2] or not np.isfinite(pred).all():
            raise ValueError("Missing forecast")
        values["p" + key] = pred[:, command.cut :]
        if errors:
            issues[key] = errors
    return values, issues


def run(data: Path, dest: Path, pin: str) -> str:
    registered, packet = study.checked(data, dest, pin)
    out = {}
    for key, st in sorted(packet["cases"].items()):
        req = r.request(data, key, st)
        if req.cut and not np.array_equal(
            req.x[:, : req.cut], r.training(data, key, st).full.x
        ):
            raise ValueError("Inconsistent command history")
        row = ids.read(dest / "allocation" / f"{key}.json", registered["cases"][key])
        values, issues = predict(row, req)
        digest = r.save(dest / "forecasts" / f"{key}.npz", **values)
        out[key] = {"arrays": digest, "issues": issues}
    return ids.write(
        dest / "forecasts.json",
        {"allocation": pin, "source": ids.sha(Path(__file__)), "cases": out},
    )[ids.DIGEST]


def verify(data: Path, dest: Path, pin: str):
    f = ids.read(dest / "forecasts.json", pin)
    if run(data, dest, f["allocation"]) != pin:
        raise ValueError("Command-only replay failed")
    return f


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("allocation")
    a = cli.parse_args()
    print(run(a.data, a.dest, a.allocation))
