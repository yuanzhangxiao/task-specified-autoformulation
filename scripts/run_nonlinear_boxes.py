"""Test region-specific RK4 lower bounds against actual protected training fits.

An archived recovery can leave every tested box. Do not use these results to
exclude a whole family, or to change the original unrestricted search.
"""

from __future__ import annotations

import argparse
import heapq
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import (
    history_certificate,
    joint_affine_bound,
    nonlinear_cases,
    nonlinear_rollout,
)

RADII = (1.0, 0.25, 0.01)
CELLS = 7
PAD = 1e-9


def refine(engine, lo: np.ndarray, hi: np.ndarray, budget: int) -> list[float]:
    """Split the least resolved leaf along its widest relative dimension."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Invalid cell budget")
    width = hi - lo
    heap = [(engine.lower(lo, hi), 0, lo, hi)]
    trace = [heap[0][0]]
    for i in range(1, budget - 1, 2):
        floor, _, a, b = heapq.heappop(heap)
        side = np.divide(
            b - a, width, out=np.zeros_like(a, dtype=float), where=width > 0
        )
        if not side.size or not side.max():
            break
        axis = side.argmax()
        center = a[axis] / 2 + b[axis] / 2
        if not a[axis] < center < b[axis]:
            break
        right, left = a.copy(), b.copy()
        right[axis] = left[axis] = center
        for j, x, y in [(i, a, left), (i + 1, right, b)]:
            heapq.heappush(heap, (max(floor, engine.lower(x, y)), j, x, y))
        trace.append(heap[0][0])
    return trace


def _probe(spec, steps, scales, rows):
    """Independently run the original discrete equations on the same full horizon."""
    solver_model = solver._Rollout(spec["graph"], spec["formula"], list(scales), steps)
    records = [solver_model.record(r) for r in solver._rows(rows, "train")]

    def run(x):
        return [y for y, _ in solver_model.run(records, x)]

    return run


def _one(v, rows, scales) -> dict:
    spec = v["spec"]
    engine = nonlinear_rollout.prepare(
        spec, rows, scales, substeps=v["substeps"], prefix=None
    )
    names = engine.parameters
    run = _probe(spec, v["substeps"], scales, rows)
    start = np.array([spec["formula"]["parameters"][k] for k in names])
    retained = np.array([v["recovered"][k] for k in names])
    old = history_certificate.bound(spec, rows, scales)["lower"]
    rank = joint_affine_bound.loss_bound(spec, rows, scales)
    global_floor = max(0.0, max(old, rank) * (1 - PAD) - PAD)
    if global_floor > v["after"]:
        raise ValueError("Invalid unrestricted loss bound")
    at_start = run(start)
    at_end = run(retained) if not np.array_equal(start, retained) else at_start
    results = []
    for radius in RADII:
        region = nonlinear_cases.local_box(v, radius)
        lo, hi = np.array([region[k] for k in names]).reshape(-1, 2).T
        trace = refine(engine, lo, hi, CELLS)
        covered = bool(np.all((lo <= retained) & (retained <= hi)))
        # These values are checks only. They never determine the box, split
        # order, or the loss threshold for excluding it.
        if trace[-1] > v["before"] + PAD or (covered and trace[-1] > v["after"] + PAD):
            raise ValueError("Incorrect conditional loss floor")
        lower, upper = engine.enclose(lo, hi)
        probes = [at_start]
        if covered and at_end is not at_start:
            probes.append(at_end)
        extra_error = False
        try:
            probes.append(run(lo * 0.25 + hi * 0.75))
        except ArithmeticError:
            extra_error = True
        for curves in probes:
            errors = []
            for i, y in enumerate(curves):
                sl = np.s_[i, :, : y.shape[1]]
                if not (np.all(lower[sl] <= y) and np.all(y <= upper[sl])):
                    raise ValueError("Point prediction escaped the enclosure")
                r = (y[:, 1:] - engine.observed[sl][:, 1:]) / engine.scales[:, None]
                errors.extend(np.sum(r * r, axis=1) / engine.counts[i])
            expected = (
                v["before"]
                if curves is at_start
                else v["after"]
                if curves is at_end
                else None
            )
            if expected is not None and not np.isclose(
                expected, np.mean(errors), atol=1e-10, rtol=1e-8
            ):
                raise ValueError("Archived loss changed")
            if np.mean(errors) + PAD < trace[-1]:
                raise ValueError("Violation on independent rollout")
        results.append(
            {
                "radius": radius,
                "trace": trace,
                "contains_retained": covered,
                "probes": len(probes),
                "additional_failed": extra_error,
                "unbounded_samples": int((~np.isfinite(lower[:, :, 1:])).sum()),
            }
        )
    return {
        "id": v["id"],
        "dimensions": len(v["free"]),
        "before": v["before"],
        "after": v["after"],
        "truth": v["truth"],
        "global_floor": global_floor,
        "boxes": results,
    }


def _job(args):
    root, plan, label, i, v, rows, scales = args
    path = root / label / f"variant-{i:03}.json"
    key = content_hash([plan, label, i, v["id"]])
    if path.exists():
        case = sealed_read(path)
        if case["key"] != key:
            raise ValueError("Checkpoint does not match")
        return case["result"]
    result = _one(v, rows, scales)
    sealed_write(path, {"key": key, "result": result})
    return result


def run(root: Path, *, workers: int, **sources) -> dict:
    """Use the full fitting archive, including every abstention."""
    if workers not in range(1, 9):
        raise ValueError("Use one to eight workers")
    cases = nonlinear_cases.load(**sources)
    files = [
        Path(p)
        for p in (
            __file__,
            nonlinear_cases.__file__,
            nonlinear_rollout.__file__,
            history_certificate.__file__,
            joint_affine_bound.__file__,
        )
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "implementation": nonlinear_cases.recovery_census.implementation(),
            "scripts": {p.name: content_hash(p.read_text()) for p in files},
            "training_only": True,
            "scope": "bounded_sensitivity_only",
            "cases": content_hash(cases),
            "prefix": None,
            "radii": list(RADII),
            "cells": CELLS,
        },
    )
    key = plan["artifact_sha256"]
    pending = []
    out = {}
    for label, case in cases.items():
        records = case["variants"]
        if not records:
            out[label] = {"reason": case["reason"]}
            continue
        out[label] = {"start": min(v["before"] for v in records), "variants": []}
        pending.extend(
            (root, key, label, i, v, case["rows"], case["scales"])
            for i, v in enumerate(records)
        )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for job, result in zip(pending, executor.map(_job, pending), strict=True):
            label = job[2]
            out[label]["variants"].append(result)
            if job[3] % 10 == 0:
                print(label, job[3], flush=True)
    return sealed_write(root / "results.json", {"plan": key, "folds": out})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "archive", "source", "orion", "previous"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(**vars(args))["artifact_sha256"])
