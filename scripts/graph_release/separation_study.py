"""Matched exact bounded-gain benchmarks on fixed transformed input histories."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash

from . import basis, bounded, locks, minimax, search
from .topology import Fact

REGIMES = ("isolated", "paired", "dense")
SEED = 42571


def generate(regime: str, i: int):
    """Use identical random values and gains before masking by design."""
    if regime not in REGIMES or i < 0:
        raise ValueError("Unknown stress control")
    rng = np.random.default_rng([SEED, i])
    names = [f"x{j}" for j in range(4)]
    terms = tuple(
        t
        for n in names
        for t in (
            basis.Term("linear", (n,), -1),
            basis.Term("square", (n,), -1),
            basis.Term("linear", (n,), 4),
        )
    )
    info = {"scale": dict.fromkeys(names, 1.0), "duration": 1.0}
    t = np.linspace(0.0, 1.0, 13)
    events = []
    for j in range(12):
        signals = {}
        for k, n in enumerate(names):
            u = rng.uniform(-1.0, 1.0, 3)
            active = (
                k == j % 4
                or regime == "dense"
                or (regime == "paired" and k == (j + 1) % 4)
            )
            signals[n] = np.r_[0.0, np.repeat(u, 4)] * active
        columns = []
        for term in terms:
            values = signals[term.sources[0]]
            if term.shape == "square":
                values = values**2
            # Exercise the actual fixed-delay integral on each ramp.
            columns.append(
                basis._filter(t, values[:, None], term.rate, info["duration"])[1:, 0]
            )
        events.append(np.column_stack(columns))
    matrix = np.vstack(events)
    used = 4 if i % 4 == 3 else 3
    sources = rng.choice(4, used, replace=False)
    active = tuple(sorted(int(j * 3 + rng.integers(3)) for j in sources))
    y = matrix[:, active] @ (
        rng.uniform(0.5, 1.5, used) * rng.choice([-1.0, 1.0], used)
    )
    y += rng.uniform(-0.003, 0.003, len(y))
    perm = rng.permutation(len(terms))
    matrix = matrix[:, perm]
    menu = [terms[j].edit("y") for j in perm]
    # Half include one disjunction consistent with the generated response.
    clause = frozenset(Fact(n, "y") for n in names[:2])
    problem = search.Problem(basis.base("y"), tuple(menu), (clause,) if i % 2 else ())
    return problem, minimax.Matrix(matrix, y, np.zeros_like(y), 0.005)


def compare(regime: str, i: int):
    problem, d = generate(regime, i)
    out = {}
    for key in ("unpruned", "proofs"):
        found, report = minimax.solve(
            problem,
            d,
            max_terms=3,
            limit=7,
            nodes=5000,
            attempts=300,
            learn=key == "proofs",
        )
        if any(
            not problem.eligible(problem.graph(s)) or not d.valid(s, b)
            for s, b in found.items()
        ):
            raise ArithmeticError("Primal verification failure")
        w = report["work"]
        out[key] = {
            "cost": report["upper"],
            "status": report["status"],
            "fits": w["fits"],
            "expanded": w["expanded"],
            "unknown": report["unknown_supports"],
            "cuts": len(report["cuts"]),
        }
    if out["unpruned"]["cost"] != out["proofs"]["cost"]:
        raise ArithmeticError("Cut policy changed optimum")
    return out


def _task(q):
    root, regime, i, plan = q
    path = root / regime / str(i)
    with _lock(path):
        return locks.stage(
            path, "result", content_hash([plan, regime, i]), lambda: compare(regime, i)
        )


def summarize(rows):
    group = {}
    for key in ("unpruned", "proofs"):
        data = [r[key] for r in rows]
        group[key] = {
            metric: sum(r[metric] for r in data)
            for metric in ("fits", "expanded", "cuts", "unknown")
        } | {
            "complete": sum(r["status"] != "incomplete" for r in data),
            "certified": sum(r["status"] == "minimum_cost" for r in data),
            "infeasible": sum(r["status"] == "infeasible_in_dictionary" for r in data),
        }
    return group | {
        "instances": len(rows),
        "fits_saved_fraction": 1
        - group["proofs"]["fits"] / max(group["unpruned"]["fits"], 1),
    }


def _code():
    return {
        "study": locks.revision("separation_study"),
        "implementation": bounded.implementation(),
    }


def run(root: Path, replicates: int, workers: int):
    if min(replicates, workers) < 1:
        raise ValueError("Need a positive protocol size")
    with _lock(root):
        code = _code()
        plan = locks.pin(root, {"replicates": replicates, "seed": SEED}, code)
        jobs = [(root, r, i, plan) for i in range(replicates) for r in REGIMES]
        results = {r: [] for r in REGIMES}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for job, value in zip(jobs, pool.map(_task, jobs), strict=True):
                results[job[1]].append(value)
        if code != _code():
            raise ValueError("Modified study")
        return sealed_write(
            root / "summary.json",
            {"plan": plan, "designs": {k: summarize(v) for k, v in results.items()}},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--replicates", type=int, default=20)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.replicates, args.workers))
