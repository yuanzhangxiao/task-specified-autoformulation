"""Count matches in training designs without making scientific claims."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import factorial, prod
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.research.specification_revision import SHARED
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks, release

from . import geometry, storage


def masks(rows: list[dict], driver: str) -> dict:
    """Require exact remaining histories. Never treat a later target as supplied."""
    layers = defaultdict(list)
    if not rows:
        raise ValueError("Empty design")
    for row in rows:
        ids.exact(row, {"inputs", "auxiliaries", "initial", "covariates", "time"})
        if (
            driver not in row["inputs"]
            or len(row["time"]) <= 1
            or not np.all(np.diff(row["time"]) > 0)
            or any(
                row[k].keys() != rows[0][k].keys()
                for k in ("inputs", "auxiliaries", "initial", "covariates")
            )
        ):
            raise ValueError("Bad schedule or undeclared driver")
        layers[tuple(row["time"])].append(row)
    current = history = 0
    orders = []
    for block in layers.values():
        context = [
            tuple(
                (k, n, e[n][k]) for n in ("initial", "covariates") for k in sorted(e[n])
            )
            for e in block
        ]
        cols = [(r, k) for r in ("inputs", "auxiliaries") for k in sorted(block[0][r])]
        x = np.asarray([[event[r][k] for r, k in cols] for event in block], float)
        if x.shape[-1] != len(block[0]["time"]):
            raise ValueError("Grid and schedule lengths differ")
        i = cols.index(("inputs", driver))
        a, b = geometry.build(x, i, context).dimensions
        current += a
        history += b
        groups = defaultdict(list)
        for e, other in enumerate(np.delete(x, i, axis=1)):
            groups[(context[e], x[e, i, 0], tuple(other.ravel()))].append(x[e, i])
        for signals in groups.values():
            v = np.array(signals)
            differing = (v != v[0]).any(axis=0)
            if differing.any():
                returns = np.any(np.logical_or.accumulate(differing) & ~differing)
                orders.append((len(v), bool(returns)))
    return {
        "current": current,
        "history": history,
        "clocks": len(layers),
        "matched_events": sum(k for k, _ in orders),
        "permutations": prod(factorial(k) for k, _ in orders),
        "history_permutations": prod(factorial(k) for k, h in orders if h),
    }


def audit(rows, formal):
    if (
        formal["initialization"] not in SHARED
        or formal["parameters"] != "shared"
        or formal["target_access"] != "initial_only"
        or formal["interpolation"] != "piecewise_linear"
        or formal["supplied_histories"] != "inputs_and_auxiliaries"
    ):
        raise ValueError("Incompatible initialization or data interface")
    role = {
        "inputs": "external_inputs",
        "auxiliaries": "auxiliaries",
        "covariates": "fixed_covariates",
        "initial": "targets",
    }
    for field, key in role.items():
        if set(rows[0][field]) != {
            a["name"] for a in formal["channels"] if a["role"] == key
        }:
            raise ValueError("Inconsistent training channels")
    output = []
    for u in sorted(rows[0]["inputs"]):
        m = masks(rows, u)
        output.extend(
            {"driver": u, "target": v, **m} for v in sorted(rows[0]["initial"])
        )
    return {
        "designs": output,
        "events": len(rows),
        "observation_error": formal["observation_error"],
        "verdict": "design_only",
        "prob": None,
    }


def run(root: Path, public: Path, method: Path, expected: str):
    archive = ids.read(method, expected)
    data = archive["tasks"]
    if {d.name for d in public.iterdir() if d.is_dir()} != set(data):
        raise ValueError("Require exactly the training roster")
    with _lock(root):
        plan = storage.bind(root, {"method": expected}, "design")
        table = {}
        for task, spec in data.items():
            _, train = release.packet(public / task)
            rows = [inputs(r) for r in train]
            if (
                content_hash(train) != spec["training"]
                or content_hash(rows) != spec["training_designs"]
            ):
                raise ValueError("Training schedules changed")
            table[task] = locks.stage(
                root / "tasks",
                task,
                plan,
                lambda r=rows, s=spec: {
                    "panel": s["panel"],
                    **audit(r, s["binding"]["formal"]),
                },
            )
        result = ids.write(
            root / "opportunities.json",
            {"plan": plan, "method": expected, "tasks": table},
        )
        return {
            "opportunities": result[ids.DIGEST],
            "presentations": len(table),
            "panels": len({r["panel"] for r in table.values()}),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "public", "method"):
        p.add_argument("--" + opt, required=True, type=Path)
    p.add_argument("--expected", required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
