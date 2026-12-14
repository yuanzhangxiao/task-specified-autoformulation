"""Challenge direct-route failures with a second, threshold-focused training loss."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.feature_refit import _square
from autoformalism.staged_topology import content_hash
from scripts import assess_training_route_refit as review

fit = review.fit
pilot = review.pilot


def violation(mse: np.ndarray, threshold: float) -> np.ndarray:
    """Return squared positive RMSE excess and its analytic gradient."""
    if mse[0] <= threshold**2:
        return np.zeros_like(mse)
    rms = np.sqrt(mse[0])
    return np.r_[(rms - threshold) ** 2, (1 - threshold / rms) * mse[1:]]


class Challenge(fit.FixedSearch):
    """Prioritize clearing both gates, then prefer smaller protected loss."""

    def evaluate(self, z, derivatives=False):
        best = self.best
        errors, features, matrix = super().evaluate(z, derivatives)
        self.best = best
        matrix[0] *= 0.001
        for channel, on, off, peak, rms, amp in self.pairs:
            diff = errors[channel, on] - errors[channel, off]
            for v, scale, metric in (
                (diff, rms, "max_relative_rmse"),
                (diff[peak : peak + 1], amp, "max_relative_peak_error"),
            ):
                matrix[0] += violation(
                    _square(v) / scale**2, fit.edits.POLICY[metric] - 0.005
                ) / len(self.pairs)
        if matrix[1:, 0].min() >= -1e-8 and (best is None or matrix[0, 0] < best[0]):
            p = dict(zip(self.e.keys, self.decode(z).tolist(), strict=True))
            self.best = float(matrix[0, 0]), p
        return errors, features, matrix


def _job(args):
    root, pin, key, contract, spec, rows, before = args
    obj, starts, focus = fit.prepare(contract, spec, rows)
    e = obj.e
    replay = e.replay({"parameters": spec["formula"]["parameters"]})[1]
    search = Challenge(e, replay, focus)
    attempts = {
        name: pilot.cache.checkpoint(
            root / "challenge-attempts",
            f"{key}-{name}",
            content_hash([pin, key, name, x]),
            partial(search.run, x, "protected"),
        )
        for name, x in starts.items()
    }
    result = pilot.cache.checkpoint(
        root / "challenge-reviews",
        key,
        content_hash([pin, key, attempts]),
        partial(review.assess_arm, e, focus, before, attempts),
    )
    return key, {"trials": attempts, "result": result}


def run(root: Path, workers: int) -> dict:
    """Keep the exploratory comparison separate from the primary decision."""
    primary = review.run(root, workers)
    with _lock(root):
        contract, rows, parents = pilot.intake()
        plan = sealed_write(
            root / "challenge-plan.json",
            {
                "source": primary["artifact_sha256"],
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scope": "Direct routes still unresolved after the paired study",
            },
        )
        pin = plan["artifact_sha256"]
        jobs = [
            (root, pin, key, contract, parents[key][0], rows, row["original"])
            for key, row in primary["models"].items()
            if row["feedback"]["route"] == "direct"
            and row["feedback"]["retain"] == "original"
        ]
        with ProcessPoolExecutor(workers) as pool:
            data = dict(pool.map(_job, jobs))
        return sealed_write(root / "challenge.json", {"plan": pin, "models": data})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = run(args.root, args.workers)
    for key, row in result["models"].items():
        print(key, row["result"]["paired_stop"], row["result"]["recovered"])
    print(result["artifact_sha256"])
