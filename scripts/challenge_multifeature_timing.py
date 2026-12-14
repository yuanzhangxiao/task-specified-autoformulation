"""Recover failed shape starts and minimize the sampled timing violation separately."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.feature_refit import _square
from autoformalism.staged_topology import content_hash
from scripts import run_multifeature_refit as pilot
from scripts.run_public_cstr_discovery import checkpoint

# The secondary shape objective breaks near-ties without dropping any guards.
SHAPE_WEIGHT = 0.001


def excess(meal, error: np.ndarray, sd: float):
    """How much higher is the largest outside sample than the largest inside?"""
    predicted = error.copy()
    predicted[:, 0] += meal.measured / sd
    allowed = abs(meal.time - meal.time[meal.center]) <= meal.allowed
    inside, outside = predicted[allowed], predicted[~allowed]
    gap = outside[np.argmax(outside[:, 0])] - inside[np.argmax(inside[:, 0])]
    gap[0] += 1e-6
    return gap if gap[0] > 0 else np.zeros_like(gap)


class TimingChallenge(pilot.joint.JointSearch):
    """Minimize summed squared peak gaps in SD while keeping every shape guard."""

    def evaluate(self, z, derivatives=False):
        errors, features, matrix = super().evaluate(z, derivatives)
        gaps = np.stack(
            [
                excess(m, errors[self.channel, m.section], self.e.scale[self.channel])
                for m in self.meals
            ]
        )
        matrix[0] = len(gaps) * _square(gaps) + SHAPE_WEIGHT * matrix[0]
        if not np.isfinite(matrix[0]).all():
            raise ArithmeticError("Invalid timing gap")
        return errors, features, matrix


def old_point(key, start):
    """Recover the previous timing-only fit of exactly this equation family."""
    name, role = key.rsplit("-", 1)
    root = pilot.catalog.ROOT if role == "edited" else pilot.recovery.ROOT
    summary = sealed_read(root / "summary.json")
    expected = pilot.EDITED if role == "edited" else pilot.catalog.SOURCE
    manifest = sealed_read(root / "search.json")
    if (
        summary["artifact_sha256"] != expected
        or manifest["artifact_sha256"] != summary["search"]
    ):
        raise ValueError("Changed timing-only reference")
    return pilot.pilot.receipt(root, manifest, f"{name}-{start}")["parameters"]


def _trial(case, mode, params, screen):
    inputs, prior = case
    search = pilot.original.source.runner.search
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    obj.engine.set_resolution(prior["fit"]["rk4_substeps"])
    cls = TimingChallenge if mode == "gap" else pilot.joint.JointSearch
    model = cls(obj, prior["fit"]["parameters"], timed=False)
    pilot.recovery._roundoff(model)
    pilot.recovery.rescale(model, screen)
    first = pilot._stage(model, params)
    first["start"] = params
    return first


def _job(args):
    directory, digest, key, case, mode, start, old, screen = args
    label = f"{key}-{mode}-{start}"
    if old is not None and old["success"] and old["terminal"] == old["parameters"]:
        return label, old
    initial = (
        case[1]["fit"]["parameters"]
        if mode == "gap" and start == "retained"
        else old_point(key, start)
    )
    result = checkpoint(
        directory / "attempts",
        label,
        content_hash([digest, label, screen, initial]),
        partial(_trial, case, mode, initial, screen),
    )
    print(label, result["stop"], result["feature_mse"], flush=True)
    if (
        old is not None
        and old["feature_mse"] is not None
        and (
            result["feature_mse"] is None
            or old["feature_mse"] + 1e-8 < result["feature_mse"]
        )
    ):
        return label, old
    return label, result


def run(root: Path, workers: int) -> dict:
    """Never count an unresolved attempt as evidence against the model."""
    search = pilot.run(root, workers)
    parent_plan = sealed_read(root / "plan.json")
    directory = root / "challenge"
    with _lock(directory):
        cases = pilot.intake()
        plan = sealed_write(
            directory / "plan.json",
            {
                "source": search["artifact_sha256"],
                "shape_weight": SHAPE_WEIGHT,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        tasks = []
        result = {}
        for key, (case, starts) in cases.items():
            for start in starts:
                label = f"{key}-shape-{start}"
                old = pilot.pilot.receipt(root, search, label)
                screen = sealed_read(root / "screen" / f"{label}.json")
                if (
                    screen["upstream"]
                    != content_hash([parent_plan["artifact_sha256"], label, "screen"])
                    or content_hash(screen["result"]) != old["screen"]
                ):
                    raise ValueError("Different sensitivity screen")
                timed = f"{key}-timed-{start}"
                result[timed] = pilot.pilot.receipt(root, search, timed)
                for mode in ("shape", "gap"):
                    tasks.append(
                        (
                            directory,
                            plan["artifact_sha256"],
                            key,
                            case,
                            mode,
                            start,
                            old if mode == "shape" else None,
                            screen["result"],
                        )
                    )
        with ProcessPoolExecutor(workers) as pool:
            result.update(pool.map(_job, tasks))
        return sealed_write(
            directory / "results.json",
            {"plan": plan["artifact_sha256"], "runs": result},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
