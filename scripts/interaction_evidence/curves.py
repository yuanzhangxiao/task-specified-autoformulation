"""Replay each selected model on the first fresh schedule and check all scores."""

from __future__ import annotations

import csv
from math import isclose
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts.shape_screen.review import summary

from . import forecast, transfer

CHOICES = ("wide", "catalog_combined", "surface_combined")


def replay(spec: dict, events: list, sd: float, expected: float) -> np.ndarray:
    """Allow initial targets, then only the inputs. Verify the reported loss."""
    model = solver._Rollout(spec["graph"], spec["formula"], ["y"], 8)
    rows = solver._rows(events, "train")
    records = []
    for row in rows:
        values = (row.targets["y"][0],) * len(row.time)
        masked = row.model_copy(update={"targets": {"y": values}})
        records.append(model.record(masked))
    predictions = model.run(
        records, [spec["formula"]["parameters"][k] for k in model.parameters]
    )
    values = np.array([p[0] for p, _ in predictions])
    targets = np.array([r.targets["y"] for r in rows])
    score = np.mean(((values[:, 1:] - targets[:, 1:]) / sd) ** 2)
    if not isclose(float(score), expected, rel_tol=1e-9, abs_tol=1e-14):
        raise ValueError("Reported score differs from masked replay")
    return values[0]


def verify(root: Path, study: dict) -> list[dict]:
    """Use the first draw in every case for illustration, never the best draw."""
    fitted, _ = summary(root, "selection")
    if fitted["artifact_sha256"] != study["receipts"]["choices"]:
        raise ValueError("Unexpected selection record")
    result = []
    for i, case in enumerate(study["cases"]):
        tag = f"r0-{i:02d}"
        choice = sealed_read(root / "selection" / tag / "result.json")
        if fitted["cases"][tag]["result"] != choice["artifact_sha256"]:
            raise ValueError("Different training decisions")
        events, _ = transfer.simulate(i, transfer.FRESH, forecast.EVENTS)
        if case["schedules"] != content_hash(events):
            raise ValueError("Different independent inputs")
        row = case["rows"][0]
        traces = {
            "time": events[0]["time"],
            "observed": events[0]["targets"]["y"],
        }
        records = {}
        for method in CHOICES:
            frozen = choice["value"]
            model = frozen["arms"][method]["exhaustive"]["model"]
            expected = row["arms"][method]["exhaustive"]["fresh"]
            traces[method] = replay(model, events, frozen["scale"], expected)
            records[method] = model["formula"]
        result.append(
            {
                "law": case["truth"],
                "seed": row["seed"],
                "traces": traces,
                "equations": records,
            }
        )
    return result


def write(path: Path, cases: list[dict]) -> None:
    """One row per time, first schedule and first draw only."""
    with path.open("w", newline="") as stream:
        csvout = csv.writer(stream)
        keys = ("time", "observed", *CHOICES)
        csvout.writerow(["law", "seed", *keys])
        for case in cases:
            series = [case["traces"][k] for k in keys]
            for values in zip(*series, strict=True):
                csvout.writerow([case["law"], case["seed"], *values])
