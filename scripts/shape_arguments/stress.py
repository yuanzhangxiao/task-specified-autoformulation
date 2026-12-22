"""Supplementary recovery stress test, conditional on the right operation.

The selector gets four randomly ordered driver columns. Unlike the primary
experiment, this uses no language-model calls, fitting or forecast schedules.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import positive
from scripts.equal_expansion import panel as forcing
from scripts.graph_release import locks

from . import panel, screen

SEED = 489112
MODES = (
    "clean",
    "noise_1pct",
    "noise_5pct",
    "decay_low",
    "decay_high",
    "copy",
    "weak",
    "weak_noise_5pct",
    "correlated",
    "correlated_noise_5pct",
)


def interventions(i: int, mode: str) -> list[dict]:
    """Use less varied input schedules and recompute the corresponding response."""
    rows = panel.simulate(i)
    if not mode.startswith(("weak", "correlated")):
        return rows
    law = panel.draw()[i]
    for row in rows:
        t = np.asarray(row["time"])
        u, v = (np.asarray(row["inputs"][k]) for k in ("u", "v"))
        if mode.startswith("weak"):
            u, v = 0.15 * u, 0.15 * v
        else:
            v = 0.95 * u + 0.05 * v
        row["inputs"] = {"u": u.tolist(), "v": v.tolist()}
        parent = positive._coefficients(t, u, v, "linear") @ [0.12, 0.35, -0.31, 1]
        row["targets"]["y"] = (parent + forcing._response(law, row, 32)).tolist()
    return rows


def signals(rows: list[dict], block: int, mode: str) -> tuple[list[dict], dict, tuple]:
    """Add two irrelevant signals or replace one with a perfect duplicate."""
    if mode not in MODES:
        raise ValueError("Unknown perturbation")
    rng = np.random.default_rng([SEED, block])
    labels = tuple(rng.permutation(4).tolist())
    a, b, c, d = ("driver_" + str(j) for j in labels)
    ordered = {"driver_" + str(k): {"center": 0, "scale": 1} for k in range(4)}
    sd = np.std([row["targets"]["y"] for row in rows])
    sigma = 0.05 if mode.endswith("noise_5pct") else 0.01 if mode == "noise_1pct" else 0
    measured = []
    for row in rows:
        t = np.asarray(row["time"])
        x, y = (row["inputs"][k] for k in ("u", "v"))
        z, w = [
            np.interp(t, np.linspace(t[0], t[-1], 9), np.r_[0, s]).tolist()
            for s in rng.uniform(-1, 1, (2, 8))
        ]
        trace = np.asarray(row["targets"]["y"]) + sd * sigma * rng.normal(size=len(t))
        measured.append(
            {
                "inputs": {a: x, b: y, c: x if mode == "copy" else z, d: w},
                "targets": {"response": trace.tolist()},
                "time": t.tolist(),
            }
        )
    return measured, ordered, (a, b)


def check(ranked: list[dict], sources: tuple[str, str], argument: str) -> dict:
    """Count every tied option against the shortlist, independent of name order."""
    pairs = []
    scores = []
    wanted = None
    for r in ranked:
        if not r["resolved"]:
            continue
        pair = tuple(r["pair"])
        exact = set(pair) == set(sources)
        expectation = argument
        if exact and pair != sources and argument in screen.RATIOS:
            expectation = screen.RATIOS[1 - screen.RATIOS.index(argument)]
        pairs.append((round(r["ranking"][0]["score"], 12), exact))
        for entry in r["ranking"]:
            if entry["score"] is None:
                continue
            score = round(entry["score"], 12)
            scores.append(score)
            if exact and entry["template"] == expectation:
                wanted = score
    best = max((s for s, _ in pairs), default=None)
    tied = [good for score, good in pairs if score == best]
    place = sum(s >= wanted for s in scores) if wanted is not None else None
    return {
        "unique_pair": tied == [True],
        "tied": len(tied) > 1,
        "includes_pair": any(tied),
        "worst_rank": place,
        "first": place == 1,
        "top_two": place is not None and place <= 2,
    }


def one(i: int, mode: str) -> dict:
    law = panel.draw()[i]
    rows, slots, actual = signals(interventions(i, mode), law.block, mode)
    rate = 0.45 * {"decay_low": 0.8, "decay_high": 1.2}.get(mode, 1.0)
    data = screen.intervals(rows, "response", slots, rate)
    ranked = screen.rank_pairs(data, law.operation())
    return check(ranked, actual, law.argument())


def _job(task: tuple) -> tuple[str, dict]:
    folder, pin, mode, i = task
    key = f"case-{i:03d}-{mode}"
    result = locks.stage(folder, key, content_hash([pin, key]), lambda: one(i, mode))
    return key, result


def run(folder: Path, workers: int) -> dict:
    cases = [i for i, law in enumerate(panel.draw()) if law.group != "nested"]
    code = [
        Path(f).read_text()
        for f in (
            __file__,
            panel.__file__,
            screen.__file__,
            positive.__file__,
            forcing.__file__,
        )
    ]
    with _lock(folder):
        pin = locks.pin(
            folder,
            {"modes": MODES, "seed": SEED, "cases": cases},
            {
                "files": content_hash(code),
                "laws": content_hash([panel.simulate(i) for i in cases]),
            },
        )
        jobs = [(folder, pin, mode, i) for i in cases for mode in MODES]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(pool.map(_job, jobs))
        fields = ("unique_pair", "tied", "includes_pair", "first", "top_two")
        summary = {}
        for mode in MODES:
            group = [results[f"case-{i:03d}-{mode}"] for i in cases]
            summary[mode] = {
                "count": len(group),
                **{f: sum(r[f] for r in group) for f in fields},
            }
        return sealed_write(
            folder / "scores.json", {"plan": pin, "cases": results, "summary": summary}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.workers)["summary"], indent=2))
