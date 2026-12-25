"""Draw from the explicit working prior and check aggregate posterior calibration."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import magnitudes
from scripts.probabilistic_assessment import posterior as post

from . import metrics

MASSES = np.array([0.4, 0.25, 0.35])
DELTA = 0.5
SEED = 419656
CHUNKS = 32
COUNT = 256


def _sample(rng, active, axes: np.ndarray):
    """Generate a true vector, then measurement errors, independent of integration."""
    n = axes.shape[1]
    signal = np.zeros(n)
    if active and rng.random() > 0.1:
        scale = rng.choice([0.125, 0.5, 1.0, 2.0, 8.0])
        signal = (
            rng.normal(size=n) / np.sqrt(2)
            if rng.integers(2)
            else rng.normal() * np.sqrt(n / 2) * axes[rng.integers(len(axes))]
        )
        signal *= scale
    return signal, signal + rng.normal(size=n)


def _one(rng, axes):
    state = int(rng.choice(3, p=MASSES))
    factors = []
    effects = []
    for j, v in enumerate(axes):
        signal, response = _sample(rng, state > j, v)
        e = post.Energy.measure(response, v)
        factors.append(
            post.combine(
                post.components(e, 1.0, 1.0, DELTA), post.REFERENCE, post.FRACTION
            )
        )
        effects.append(np.sqrt(np.mean(signal**2) * 2) > DELTA)
    truth = [state == 0, state == 1, state == 2, state != 0, any(effects), effects[1]]
    return [list(map(int, truth)), post.update(MASSES, *factors).tolist()]


def _chunk(k: int) -> dict:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, k]))
    axes = []
    for shape in ((2, 9), (1, 6)):
        v = rng.normal(size=shape)
        axes.append(v / np.linalg.norm(v, axis=1)[:, None])
    return {"rows": [_one(rng, axes) for _ in range(COUNT)]}


def assess(labels, probs) -> dict:
    """Conditional on the data, standardized sums should have unit variance."""
    stats = metrics.binary(probs, labels)
    variance = float(np.sum(probs * (1 - probs)))
    if not variance:
        raise ValueError("Degenerate conditional variance")
    stats["standardized_error"] = float((labels - probs).sum() / math.sqrt(variance))
    return stats


def run(output: Path, chunks: int = CHUNKS):
    """Checkpoint samples in bounded, independently reproducible subsets."""
    if type(chunks) is not int or not 1 <= chunks <= CHUNKS:
        raise ValueError("Invalid draw count")
    with _lock(output):
        token = locks.pin(
            output,
            {"chunks": chunks, "seed": SEED},
            {
                Path(f).name: ids.sha(Path(f))
                for f in (
                    __file__,
                    metrics.__file__,
                    post.__file__,
                    magnitudes.__file__,
                )
            },
        )
        all_rows = np.concatenate(
            [
                locks.stage(output, f"block-{k}", token, lambda k=k: _chunk(k))["rows"]
                for k in range(chunks)
            ]
        )
        stats = {
            s: assess(all_rows[:, 0, j], all_rows[:, 1, j])
            for j, s in enumerate(post.KEYS)
        }
        return {
            "n": len(all_rows),
            "digest": storage.export(output / "calibration.json", stats),
            "standardized_error": {
                k: v["standardized_error"] for k, v in stats.items()
            },
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
