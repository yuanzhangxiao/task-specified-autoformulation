"""Isolate the first concentration-space fitting step on the complete training set."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_curve_guard as trial
from scripts import t2_meal_curve_guard as guard

local = guard.local


def run(root: Path, source: Path) -> dict:
    summary = sealed_read(root / "summary.json")
    fixed = sealed_read(source / "fits/full/96.json")
    rows = trial.capacity.prior.base.load_rows()
    ep = fixed["value"]
    cohort = guard._Cohort.build(ep, [rows[i] for i in ep["fit_ids"]])
    step = slice(None, None, cohort.sys.forcing.substeps)
    x = cohort.response[:, step]
    a = np.asarray(ep["alpha"])
    log_ratio = x @ a
    base = cohort.base_i[:, step]
    p = base * np.exp(np.clip(log_ratio, -3, 3))
    sd = np.sqrt(cohort.variances["I"])
    j = (x[:, 1:] * (p * (abs(log_ratio) < 3))[:, 1:, None] / sd).reshape(-1, len(a))
    residual = ((p[:, 1:] - cohort.obs_i[:, 1:]) / sd).ravel()
    h = j.T @ j / len(j) + guard.GAUSS_NEWTON_RIDGE * np.eye(len(a))
    a = a - solve(h, j.T @ residual / len(j), assume_a="pos")
    insulin = cohort.base_i * np.exp(np.clip(cohort.response @ a, -3, 3))
    sys = cohort.sys
    d = cohort.obs_u - (sys.forcing.uii + local._disposal(sys, insulin))[:, step]
    standardized = d[:, 1:] / sys.disposal_scale
    beta = local._ridge(
        cohort.kernel[:, step][:, 1:], standardized, np.ones_like(standardized)
    )
    model = ep | {"alpha": a.tolist(), "beta": beta.tolist()}
    events = {
        i: trial.measure(row, local.predict(model, row), cohort.variances)
        for i, row in rows.items()
    }
    full_lists = {}
    for i, v in events.items():
        if v["meal_count"]:
            obs, pred = (v["prominent_peaks"][k] for k in ("observed", "forecast"))
            full_lists[i] = len(obs) == len(pred) and all(
                abs(a - b) <= 10 for a, b in zip(obs, pred, strict=True)
            )
    metrics = trial.aggregate(events)
    return sealed_write(
        root / "objective-control.json",
        {
            "frozen_campaign": summary["artifact_sha256"],
            "fixed96": fixed["artifact_sha256"],
            "fit_ids": ep["fit_ids"],
            "training_only": True,
            "metrics": metrics,
            "all_peaks_and_meal_checks": [
                i for i in metrics["all_meal_checks_matched"] if full_lists[i]
            ],
            "all_peak_lists": full_lists,
            "events": events,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=trial.DEFAULT)
    cli.add_argument("--source", type=Path, default=trial.capacity.DEFAULT)
    args = cli.parse_args()
    result = run(args.root, args.source)
    print(
        result["metrics"]["target_nmse"],
        len(result["metrics"]["all_meal_checks_matched"]),
        len(result["all_peaks_and_meal_checks"]),
    )
