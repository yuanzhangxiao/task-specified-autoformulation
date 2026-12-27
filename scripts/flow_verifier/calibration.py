"""Check the feature coverage calculation on synthetic noisy observations."""

from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import measurement

from . import features

PLAN = ids.PROJECT / "docs/PHASE_C_FLOW_SENSITIVITY.md"
SIGMA = 0.075
SIZE = 100
BLOCKS = 100
SEED = 107391


def signals():
    """The first point is an exact common start. Two limiting times are tied."""
    t = np.arange(25, dtype=float)
    return t, np.array(
        [
            np.interp(t, [0, 8, 24], [0.0, 1.0, 0.25]),
            np.interp(t, [0, 6, 12, 18, 24], [0.0, -0.8, 0.0, 0.8, 0.05]),
            0.29 * (t / t[-1]) ** 2,
        ]
    )


def misses(truth: features.Sample, sample: features.Sample) -> set[str]:
    errors = set()
    if not sample.peak[0] <= truth.peak[0] <= sample.peak[1]:
        errors.add("peak")
    if not sample.times or sample.recovery is None:
        errors.add("open")
    else:
        if not set(truth.times) <= set(sample.times):
            errors.add("time")
        if (
            truth.recovery
            and not sample.recovery[0] <= truth.recovery[0] <= sample.recovery[1]
        ):
            errors.add("recovery")
    return errors


def draw(block: int, count: int = SIZE) -> dict:
    if type(block) is not int or block < 0 or type(count) is not int or count < 1:
        raise ValueError("Invalid randomization block")
    rng = np.random.default_rng([SEED, block])
    t, shape = signals()
    truth = [features.bounds(t, x, 0.0) for x in shape]
    stats = {mode: Counter() for mode in ("point", "simultaneous")}
    total = len(shape) * (len(t) - 1)
    for _ in range(count):
        error = rng.normal(0, SIGMA, size=shape.shape)
        error[:, 0] = 0.0
        for name, counts in stats.items():
            width = SIGMA * measurement.critical(1 if name == "point" else total)
            problems = set()
            for tr, values in zip(truth, shape + error, strict=True):
                problems.update(misses(tr, features.bounds(t, values, float(width))))
            outside = bool(problems - {"open"})
            level = bool(np.abs(error).max() > width)
            if outside and not level:
                raise ArithmeticError("Feature excluded inside the measurement box")
            counts.update(problems)
            counts.update(
                n=1,
                levels_outside=int(level),
                features_outside=int(outside),
                open_only=int("open" in problems and not outside),
            )
    return {k: dict(v) for k, v in stats.items()}


def run(folder: Path, *, blocks: int = BLOCKS, verify: bool = False):
    """One draw is an entire panel. Fix random streams across strategies."""
    if blocks < 1:
        raise ValueError("No replicates")
    t, x = signals()
    total = len(x) * (len(t) - 1)
    with _lock(folder):
        spec = {
            "plan": ids.sha(PLAN),
            "sources": [
                ids.sha(Path(p))
                for p in [features.__file__, measurement.__file__, __file__]
            ],
            "numpy": np.__version__,
            "blocks": blocks,
            "block": SIZE,
            "seed": SEED,
            "sigma": SIGMA,
            "n": total,
            "signals": x.tolist(),
        }
        pin = ids.write(folder / "plan.json", spec)[ids.DIGEST]
        stats = {"point": Counter(), "simultaneous": Counter()}
        for k in sorted(range(blocks), reverse=verify):
            name = f"draw_{k:05d}"
            key = ids.content_hash([pin, k])
            if verify:
                out = draw(k)
                ids.read(
                    folder / "blocks" / (name + ".json"),
                    ids.content_hash({"plan": key, "value": out}),
                )
            else:
                out = locks.stage(folder / "blocks", name, key, lambda k=k: draw(k))
            for mode in stats:
                stats[mode].update(out[mode])
        result = {}
        for mode, r in stats.items():
            z = measurement.critical(1 if mode == "point" else total)
            result[mode] = dict(r) | {
                "z": z,
                "level_coverage_exact": math.erf(z / math.sqrt(2)) ** total,
            }
        return ids.write(folder / "results.json", {"plan": pin, "results": result})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))
