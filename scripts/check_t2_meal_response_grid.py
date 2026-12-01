"""Reintegrate the selected meal-response model on a fourfold finer grid."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_constrained_recovery as trial
from scripts import t2_meal_local_response as local


def check(path: Path) -> dict:
    """Keep fitted coefficients and centers fixed. Recheck every training meal."""
    rows = trial.capacity.prior.base.load_rows()
    model = sealed_read(path / "model.json")
    source = model["endpoint"]
    finer = deepcopy(source)
    is_parent = model["family"] == "parent"
    if not is_parent and model["family"] not in (
        "fixed96",
        "constrained96",
        "guarded96",
    ):
        raise ValueError("Unknown selected meal model")
    base = (finer if is_parent else finer["reference"])["parent"]
    substeps = base["substeps"]
    base["substeps"] *= 4
    var = {k: v**2 for k, v in base["scales"].items()}
    predict = trial.capacity.prior.seq.predict if is_parent else local.predict
    if model["family"] == "guarded96":
        from scripts import t2_meal_curve_guard

        predict = t2_meal_curve_guard.predict
    cases = {}
    for i, row in rows.items():
        p, q = (predict(ep, row) for ep in (source, finer))
        before, after = (trial.capacity.measure(row, v, var) for v in (p, q))
        cases[i] = {
            "checks_original": before["checks"],
            "checks_refined": after["checks"],
            "maximum_curve_difference": {
                k: float(np.max(np.abs(p[k] - q[k]))) for k in var
            },
            "refined_peaks": after.get("prominent_peaks"),
            "refined_nmse": after["nmse"],
        }
    return sealed_write(
        path / "grid-check.json",
        {
            "model": model["artifact_sha256"],
            "substeps_per_interval": [substeps, substeps * 4],
            "events_with_changed_checks": [
                k
                for k, v in cases.items()
                if v["checks_original"] != v["checks_refined"]
            ],
            "events": cases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=trial.DEFAULT)
    result = check(parser.parse_args().source)
    print(result["events_with_changed_checks"])
