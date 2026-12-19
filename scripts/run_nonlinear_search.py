"""Paired, training-only comparisons for nonlinear fit bounds on public events."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import fitting_intake as intake
from scripts import nonlinear_response as response
from scripts import nonlinear_search as search

SIZES = (64, 128, 256)
REPEATS = 2
GAP = 0.001
MAX_CELLS = 16385


def cases(rows: list[dict]) -> list[tuple[str, str]]:
    """A distinct comparison for every varying public driver and varying target."""
    first = rows[0]
    drivers = set()
    for field in ("inputs", "auxiliaries"):
        for k in first[field]:
            if np.ptp(np.concatenate([r[field][k] for r in rows])) > 0:
                drivers.add(k)
    return [
        (s, t)
        for t in sorted(first["targets"])
        for s in sorted(drivers)
        if np.ptp(np.concatenate([r["targets"][t] for r in rows])) > 0
    ]


def _clock(fn, *args, **kwargs):
    begin, cpu = time.perf_counter(), time.process_time()
    output = fn(*args, **kwargs)
    return output, {
        "cpu": time.process_time() - cpu,
        "elapsed": time.perf_counter() - begin,
    }


def run_pair(panel: response.Panel, size: int, reverse: bool) -> tuple[dict, list]:
    """Run independently in both orders with separate caches. Clock only the search."""
    checks = []
    times = []
    for j in range(REPEATS):
        data = {}
        t = {}
        for a in [True, False] if (j + int(reverse)) % 2 else [False, True]:
            data[a], t["screen" if a else "full"] = _clock(
                search.grid, panel, size, prune=a
            )
        result = search.audit(data[False], data[True])
        checks.append(result | {"exclusions": content_hash(data[True][2])})
        times.append(t)
    if any(item != checks[0] for item in checks):
        raise ValueError("Non-reproducible fit or skip")
    return checks[0], times


def compare(panel: response.Panel, reverse: bool) -> tuple[dict, dict]:
    """Always report the achieved gap, including incomplete certificates."""
    val, timing = {}, {}
    for n in SIZES:
        val[str(n)], timing[str(n)] = run_pair(panel, n, reverse)
    cont, timing["continuous"] = _clock(search.continuous, panel, GAP, MAX_CELLS)
    local, timing["local"] = _clock(search.local, panel)
    if (
        any(item["full"]["loss"] < cont["lower"] for item in val.values())
        or local["loss"] < cont["lower"]
    ):
        raise ValueError("Feasible fit violated continuous lower bound")
    return {
        "grid": val,
        "continuous": cont,
        "local": local,
        "duration": panel.duration,
        "input_min": panel.lo,
        "input_span": panel.span,
        "output_scale": panel.scale,
    }, timing


def fingerprint(panel: response.Panel) -> str:
    """Identify identical numerical objectives even under renamed signals."""
    h = hashlib.sha256()
    for x in (panel.t, panel.x, panel.b):
        h.update(str(x.shape).encode("ascii"))
        h.update(np.asarray(x, dtype="<f8").tobytes())
    return h.hexdigest()


def run(root: Path, *, public: Path = intake.public.PUBLIC) -> dict:
    """Seal the roster before fitting. Reuse completed driver/target trials."""
    roster = {}
    panels = {}
    for path in sorted(public.glob("phase_c_*")):
        if not path.is_dir() or path.is_symlink():
            raise ValueError("Expected real public release directories")
        task = path.name
        rows = intake.public.events(path, "train")
        items = []
        for s, t in cases(rows):
            panel = response.prepare(rows, s, t)
            digest = fingerprint(panel)
            panels.setdefault(digest, panel)
            items.append([s, t, digest])
        roster[task] = {
            "train": content_hash(rows),
            "events": [r["trajectory_id"] for r in rows],
            "cases": items,
        }
    if not panels:
        raise ValueError("No varying public driver and target")
    files = [
        Path(p)
        for p in (
            __file__,
            response.__file__,
            search.__file__,
            intake.__file__,
            intake.public.__file__,
            response._rows.__code__.co_filename,
        )
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "nonlinear-response-2",
            "data": roster,
            "training_only": True,
            "runtime": _runtime(),
            "code": {p.name: content_hash(p.read_text()) for p in files},
            "domain": list(response.DOMAIN),
            "divisions": list(SIZES),
            "absolute_tolerance": GAP,
            "max_cells": MAX_CELLS,
            "repeats": REPEATS,
        },
    )
    records = []
    times = []
    key = plan["artifact_sha256"]
    for task, details in roster.items():
        for driver, target, digest in details["cases"]:
            if digest not in panels:
                continue
            panel = panels.pop(digest)
            ident = {
                "task": task,
                "driver": driver,
                "target": target,
                "plan": key,
                "objective": digest,
            }
            f = root / "cases" / f"{len(records):03}.json"
            if f.exists():
                trial = sealed_read(f)
                if trial["id"] != ident:
                    raise ValueError("Wrong case or run")
            else:
                result, timing = compare(panel, bool(len(records) % 2))
                trial = sealed_write(
                    f, {"id": ident, "result": result, "seconds": timing}
                )
            records.append(ident | trial["result"])
            times.append(trial["seconds"])
            c = trial["result"]["continuous"]
            if not math.isfinite(c["gap"]):
                raise ArithmeticError("Invalid achieved gap")
            print(task, driver, target, "gap", format(c["gap"], ".4g"), flush=True)
    results = sealed_write(root / "results.json", {"plan": key, "cases": records})
    sealed_write(
        root / "timing.json", {"results": results["artifact_sha256"], "cases": times}
    )
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(args.root)["artifact_sha256"])
