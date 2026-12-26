"""Independent controlled menus of instantaneous and lagged contributions."""

from __future__ import annotations

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.llm.staged_topology import atomic_json
from autoformalism.staged_topology import content_hash
from scripts.competing_hypotheses.numerics import response
from scripts.competing_hypotheses.proximity import Design, Point
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export

from . import score_study, scoring


def family(n: int) -> Design:
    """Each input needs memory and must have no instantaneous bypass."""
    if n not in (2, 3, 4):
        raise ValueError("Unregistered menu size")
    rng = np.random.default_rng([scoring.SEED, 1000 + n, 0])
    t = np.linspace(0.0, 1.0, 97)
    knots = np.linspace(0.0, 1.0, 9)
    keys = []
    effects = []
    for i in range(n):
        x = np.array([np.interp(t, knots, z) for z in rng.normal(size=(4, len(knots)))])
        x = x - x[:, :1]
        keys.extend((f"lag_{i}", f"no_bypass_{i}"))

        def norm(z, i=i):
            return z[:, 1:].ravel() * ((-1) ** i) / np.sqrt(n * np.mean(z[:, 1:] ** 2))

        delayed = norm(response(t, x, i + 2))
        direct = norm(x)
        effects.append((delayed, np.zeros_like(delayed), direct, delayed + direct))
    rows = []
    for h in product(range(4), repeat=n):
        mean = sum((v[j] for v, j in zip(effects, h, strict=True)))
        fails = set()
        for i, j in enumerate(h):
            if j in (1, 2):
                fails.add(keys[2 * i])
            if j in (2, 3):
                fails.add(keys[2 * i + 1])
        rows.append(
            Point("".join(map(str, h)), frozenset(fails), mean, max(h) <= 1, {})
        )
    return Design(tuple(keys), tuple(rows))


def evaluate(n: int, root: Path) -> dict:
    report, times = scoring.study(family(n), 1000 + n, 0)
    atomic_json(
        root / f"scale_{n}.timing.json",
        {"result_sha256": content_hash(report), "timing": times},
    )
    return report


def run(root: Path) -> dict:
    settings = {"name": "size_control_1", **score_study.specification()}
    with _lock(root):
        plan = locks.pin(root, settings, score_study.code("scale_control"))
        tasks = {
            str(n): locks.stage(root, f"scale_{n}", plan, partial(evaluate, n, root))
            for n in (2, 3, 4)
        }
        digest = export(
            root / "results.json", {"config": settings, "plan": plan, "tasks": tasks}
        )
        return {"digest": digest, "plan": plan}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(run(parser.parse_args().root)))
