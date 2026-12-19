"""Simulate event selection on sealed prediction banks from the controlled study."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash

from . import causal_assess as ca
from . import design, invariant_study, language, locks, projection
from . import projection_study as ps
from .topology import Fact

SEED = 381427
INSIDE = 4096
OUTSIDE = 1024


def _restore(folder: Path, parent: str, key: str, idx: int) -> tuple:
    original = sealed_read(folder / "metrics.json")
    if original["plan"] != content_hash([parent, key, idx]):
        raise ValueError("Wrong source fit")
    a, b = ps.generate(ps.CASES[key], idx)
    c = language.interpret(ps.PROMPT, a)
    with TemporaryDirectory() as d:
        copy = copytree(folder, Path(d) / "source")
        digest = invariant_study._digest(copy)
        bank = ca.train_bank(copy, c, a)
        if digest != invariant_study._digest(copy):
            raise ValueError("Missing original candidate")
    issued = ca.issue(bank, [inputs(r) for r in b], c)
    if content_hash(issued) != original["value"]["receipt"]:
        raise ValueError("Changed ODE predictions")
    claim = ca._statements(c)["y/forbidden_u"]
    labels = np.array(
        [
            claim.holds(frozenset(Fact(*f) for f in issued["members"][name]["support"]))
            for name in sorted(issued["members"])
        ],
        bool,
    )
    law = projection.Mixture.bank(issued, c["independent_gaussian_sd"], reserve=0.0)
    return law, labels, b, c


def _menu(law: projection.Mixture, events: int) -> list[projection.Mixture]:
    if events < 1 or law.means.shape[1] % events:
        raise ValueError("Unequal event lengths")
    return [
        projection.Mixture(m, law.log_weights, law.sd)
        for m in np.split(law.means, events, axis=1)
    ]


def _evaluate(law, labels, chosen, observations, truth):
    options = _menu(law, len(chosen["work"]))
    pieces = np.split(observations, len(options), axis=1)
    scores = np.array(
        [
            np.mean((design.probabilities(m, labels, x) - truth) ** 2)
            for m, x in zip(options, pieces, strict=True)
        ]
    )
    all_events = float(
        np.mean((design.probabilities(law, labels, observations) - truth) ** 2)
    )
    choice = float(scores[chosen["choice"]])
    return {
        "choice": choice,
        "uniform": float(scores.mean()),
        "all": all_events,
        "gain": float(scores.mean() - choice),
    }


def _trial(folder: Path, source: Path, parent: str, pin: str, key: str, idx: int):
    law, labels, b, c = _restore(source, parent, key, idx)
    chosen = locks.stage(
        folder,
        "design",
        pin,
        lambda: design.select(_menu(law, len(b)), labels, seed=SEED + idx),
    )
    if chosen["choice"] is None:
        return {"status": chosen["status"]}
    # Independent evaluation streams start only after the choice is saved.
    rng = np.random.default_rng([SEED, idx, 2])
    outputs, idxs = design.draw(law, rng, INSIDE)
    inside = _evaluate(law, labels, chosen, outputs, labels[idxs].astype(float))
    actual = ps.CASES[key]
    mu = ca._values([row["targets"] for row in b], c["independent_gaussian_sd"])
    y = mu + ps._noise(
        np.random.default_rng([SEED, idx, 3]), OUTSIDE, len(b), actual.rho
    )
    outside = _evaluate(law, labels, chosen, y, float(actual.gain == 0.0))
    i = chosen["choice"]
    return {
        "status": chosen["status"],
        "metric": {
            "analytic_only": float(sum(chosen["work"]) == 0),
            "gap": chosen["regret_bound"],
            "draws": sum(chosen["work"]),
            "prior": chosen["prior_brier"],
            "analytic_lo": chosen["analytic"][i][0],
            "analytic_hi": chosen["analytic"][i][1],
            **{"inside_" + k: v for k, v in inside.items()},
            **{"physical_" + k: v for k, v in outside.items()},
        },
    }


def _work(q):
    root, source, parent, plan, key, i = q
    loc = Path(key) / str(i)
    pin = content_hash(
        [plan, key, i, sealed_read(source / loc / "metrics.json")["artifact_sha256"]]
    )
    with _lock(root / loc):
        return locks.stage(
            root / loc,
            "audit",
            pin,
            lambda: _trial(root / loc, source / loc, parent, pin, key, i),
        )


def _summarize(rows):
    active = [row["metric"] for row in rows if "metric" in row]
    totals = {}
    for k in active[0] if active else ():
        x = [a[k] for a in active]
        totals[k] = {
            "mean": float(np.mean(x)),
            "across_fit_se": float(np.std(x, ddof=1) / np.sqrt(len(x)))
            if len(x) > 1
            else None,
        }
    return {
        "counts": dict(Counter(v["status"] for v in rows)),
        "active": len(active),
        "max_gap": max((v["gap"] for v in active), default=None),
        "means": totals,
    }


def _code():
    return {
        "source": ps._code(),
        "helpers": locks.revision("invariant_study", "design", "risk", "design_study"),
    }


def run(root: Path, source: Path, workers: int = 1):
    with _lock(root):
        registered = sealed_read(source / "plan.json")
        result = sealed_read(source / "summary.json")
        if (
            registered["code"] != ps._code()
            or registered["artifact_sha256"] != result["plan"]
        ):
            raise ValueError("Different source study")
        code = _code()
        pin = locks.pin(
            root,
            {
                "source": result["artifact_sha256"],
                "inside": INSIDE,
                "outside": OUTSIDE,
                "seed": SEED,
            },
            code,
        )
        rows = {k: [] for k in ps.CASES}
        jobs = [
            (root, source, result["plan"], pin, k, i)
            for i in range(result["fits_per_scenario"])
            for k in ps.CASES
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for q, r in zip(jobs, pool.map(_work, jobs), strict=True):
                rows[q[4]].append(r)
                if q[4] == list(rows)[-1]:
                    print("Verified fit group", q[5] + 1, flush=True)
        if code != _code():
            raise ValueError("Changed study")
        return sealed_write(
            root / "summary.json",
            {"plan": pin, "cases": {k: _summarize(v) for k, v in rows.items()}},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.source, args.workers)["artifact_sha256"])
