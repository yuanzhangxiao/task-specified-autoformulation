"""Fit shared causal models of both insulin peaks on the original twelve events."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import double_peak as dp
from autoformalism.staged_topology import content_hash
from scripts import report_feature_refit as original
from scripts import run_response_memory as parent
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-double-peak-20261214")
PHASE = "4a60224cdde8c67fcb3cedb6ae1182be3521919b69d4923f48bf7fb020ab9e39"
SOURCE = "cad3684d35812d89eaf5355ae23365a1839f9cfeaf9c6349dc2c28177e21f576"
STARTS = ("retained", "slower")
LIMIT = 110


def intake():
    """Request one matched diagnostic on the prior display parent."""
    from scripts.assess_phase_separation import ROOT as diagnostics

    slope = sealed_read(diagnostics / "summary.json")
    if slope["artifact_sha256"] != PHASE or not any(
        row["action"] == "probe_existing_memory_interaction"
        for row in slope["models"][original.KEY]["feedback"].values()
    ):
        raise ValueError("Expected a previous phase-separation request")
    report = sealed_read(parent.ROOT / "summary.json")
    if (
        report["artifact_sha256"] != SOURCE
        or report["feedback"][original.KEY]["action"] != "retain_original"
    ):
        raise ValueError("Different upstream challenge")
    return parent.intake()[original.KEY, parent.CONTROL]


def setup(case):
    """Protect the same full trajectories and the administered input contrast."""
    model = parent.problem(case, parent.CONTROL, 10.0)
    model.fn = lambda errors: dp.landmarks(model.meals, errors[model.channel])
    return model


def controls(model, family, start, params):
    """Transform additive gains together with the relaxation rate."""
    initial = dict(params)
    first = start == STARTS[0]
    if family not in ("control", "interaction"):
        initial.update(
            fastRate=-np.log(7 if first else 11), slowRate=-np.log(20 if first else 35)
        )
        if not first:
            initial.update(
                auto1b0=0.25,
                auto1b1=0.0,
                auto1b2=0.0,
                auto1a=-0.72,
                shapeGain0=1.5,
                shapeGain1=1.8,
                shapeGain2=1.0,
                shapeGain3=0.4,
            )
    rate = model.names.index("auto1r")
    gains = [model.names.index(k) for k in ("revisionGain0", "revisionGain1")]
    active = model.active
    if len(active) != len(model.e.keys):
        raise ValueError("Expected all parameters free")
    x = model.e.vector(initial)
    k = np.exp(x[rate]) / np.sqrt(300.0)
    x[gains] /= k
    if not first:
        x[gains] = (22.0, 25.0)
    # Scale input gain by its conditional steady contribution.
    x[rate] = np.log(np.sqrt(300.0) / (3.0 if first else 10.0))
    low = np.full(len(x), -15.0)
    high = -low
    for i, key in enumerate(model.names):
        if key.startswith("revisionGain"):
            low[i], high[i] = 0.0, 200.0
        elif key == "revisionLogRate":
            low[i], high[i] = -np.log(300.0), 0.0
        elif key == "fastRate":
            low[i], high[i] = -np.log(60.0), -np.log(1.0)
        elif key == "slowRate":
            low[i], high[i] = -np.log(150.0), -np.log(4.0)
        elif key.startswith("shapeGain") and family != "interaction":
            low[i] = 0.0
        elif key in ("auto1r", "auto0r", "autoM0r"):
            low[i], high[i] = (
                -5.0,
                np.log(np.sqrt(300.0) * (2 if key == "auto1r" else 0.5)),
            )
    return x, low, high, rate, gains


def trial(case, params, family, start):
    """Use safeguarded least squares to locate a candidate for exact replay."""
    model = setup(case)
    initial = case[1]["fit"]["parameters"] | params
    x, lo, hi, r, gains = controls(model, family, start, initial)
    cache = {}

    def physical(v):
        p = v.copy()
        p[gains] *= np.exp(p[r]) / np.sqrt(300.0)
        return p

    def residual(v, jac=False):
        if np.array_equal(v, cache.get("v")) and (not jac or "jac" in cache):
            return cache["jac" if jac else "err"]
        p = physical(v)
        z = model.encode(p)
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            try:
                errors, features, matrix = model.evaluate(z, jac)
            except ArithmeticError:
                if jac or "err" not in cache:
                    raise
                return np.full(len(cache["err"]), 1e6)
        cache.clear()
        guard = matrix[1:].copy()
        guard[guard[:, 0] >= 0] = 0
        # Domain violations are absolute normalized levels. Other violations
        # measure excess ratios relative to the original acceptance budgets.
        i = len(model.e.rows)
        guard[i : i + len(model.records) * len(model.e.names)] *= 40
        point = errors.reshape(-1, errors.shape[-1]) / np.sqrt(errors[..., 0].size)
        stack = np.vstack([features, point, guard * 3])
        cache.update(v=v.copy(), err=stack[:, 0])
        if not jac:
            return cache["err"]
        grad = stack[:, 1:] / model.units
        grad[:, r] += grad[:, gains] @ p[gains]
        grad[:, gains] *= np.exp(p[r]) / np.sqrt(300.0)
        cache["jac"] = grad
        return grad

    res = least_squares(
        residual,
        x,
        jac=partial(residual, jac=True),
        bounds=(lo, hi),
        x_scale="jac",
        max_nfev=LIMIT,
        ftol=1e-7,
        xtol=1e-8,
    )

    def pars(v):
        return dict(zip(model.e.keys, physical(v).tolist(), strict=True))

    final = pars(res.x)
    min_slack = float(model.evaluate(model.encode(physical(res.x)))[2][1:, 0].min())
    return {
        "initial": pars(x),
        "parameters": final,
        "cost": float(res.cost),
        "calls": res.nfev,
        "jacobians": res.njev,
        "success": res.success,
        "stop": res.message,
        "optimality": float(res.optimality),
        "min_slack": min_slack,
    }


def identity():
    return parent.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(dp.__file__))
    }


def _job(args):
    root, plan, cases, starts, family, start = args
    label = f"{family}-{start}"
    record = checkpoint(
        root / "fits",
        label,
        content_hash([plan, label]),
        partial(trial, cases[family], starts[start], family, start),
    )
    print(
        label,
        record["calls"],
        record["stop"],
        record["cost"],
        record["min_slack"],
        flush=True,
    )
    return label, record


def run(root: Path, workers: int):
    if not 1 <= workers <= 8:
        raise ValueError("Use 1 to 8 workers")
    with _lock(root):
        case, starts = intake()
        cases = {name: dp.edit(case, name) for name in dp.FAMILIES}
        plan = sealed_write(
            root / "plan.json",
            {
                "parent": original.KEY,
                "source": SOURCE,
                "code": identity(),
                "cases": content_hash(cases),
                "starts": content_hash(starts),
                "limit": LIMIT,
            },
        )
        jobs = [
            (root, plan["artifact_sha256"], cases, starts, family, start)
            for family in reversed(dp.FAMILIES)
            for start in STARTS
        ]
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, jobs))
        if identity() != plan["code"]:
            raise ValueError("Changed search")
        return sealed_write(
            root / "results.json", {"plan": plan["artifact_sha256"], "fits": results}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
