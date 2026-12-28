"""Synthetic observational twins. No empirical data, model selection or fitting."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import calibrate, comparisons, order_bound
from scripts.verification_feedback import revise


def simulate(drives: np.ndarray, b: float, d: float, step: float) -> np.ndarray:
    """z'=u-bz and y'=z-dy from zero, exact linear dynamics on each plateau."""
    if (
        drives.ndim != 2
        or min(drives.shape) < 1
        or not np.isfinite(drives).all()
        or not np.isfinite([b, d, step]).all()
        or min(b, d, step) <= 0
    ):
        raise ValueError("Expected finite plateaus, positive rates and step")
    transition = expm(
        np.array([[-b, 0.0, 1.0], [1.0, -d, 0.0], [0.0, 0.0, 0.0]]) * step
    )
    states = np.zeros((2, len(drives), drives.shape[1] + 1))
    for i, u in enumerate(drives.T):
        states[:, :, i + 1] = transition[:2] @ np.vstack((states[:, :, i], u))
    return states


def check(d, pairs, x, y) -> dict:
    """All hypotheses and mappings are fixed even in the uninformative controls."""
    level = d.compare(y, x)
    contrast = comparisons.contrast(d, y, x, pairs)
    return {
        "status": level["status"],
        "levels": {k: v["nmse"] for k, v in level.get("fixed", {}).items()},
        "chosen": level.get("selection_counts", {}),
        "ties": level.get("sensitivity", {}),
        "contrast": contrast.get("fixed", {}),
        "contrast_status": contrast["status"],
        "radii": {k: order_bound.radius(z, z, y) for k, z in x.items()},
    }


def controls() -> dict:
    """One measured output and two indistinguishable cascades under every input."""
    drives = np.repeat(
        [[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1], [0.5, 0.5, 0.5, 0.5]],
        20,
        axis=1,
    )
    b, d, step = 2.0, 0.5, 0.075
    a, y = simulate(drives, b, d, step)
    w, v = simulate(drives, d, b, step)
    p = calibrate.Events.build(
        [y.shape[1]] * len(y), [f"command-{i}" for i in range(len(y))]
    )
    pairs = [comparisons.Pair(i, j, "u") for i, j in combinations(range(len(y)), 2)]
    maps = {"fast": a.ravel(), "slow": w.ravel()}
    probes = {
        "fast": a.ravel(),
        "slow": w.ravel(),
        "rescaled": 3 * a.ravel() + 0.25,
        "constant": np.ones(y.size),
    }
    audit = {k: check(p, pairs, maps, s) for k, s in probes.items()}
    audit["two_units"] = check(
        p, pairs, {"fast": a.ravel(), "other": 2 * a.ravel()}, a.ravel()
    )
    return {
        "drive": drives.tolist(),
        "b": b,
        "d": d,
        "step": step,
        "fast": a.tolist(),
        "slow": w.tolist(),
        "y": y.tolist(),
        "alternative": v.tolist(),
        "max_visible_gap": float(np.max(abs(y - v))),
        "max_latent_gap": float(np.max(abs(w - a))),
        "max_transform_gap": float(np.max(abs(w - (a + (b - d) * y)))),
        "audits": audit,
    }


def run(dest: Path, *, verify: bool = False) -> str:
    with _lock(dest):
        return revise.record(
            dest,
            "twins",
            {
                "implementation": {
                    Path(p).name: ids.sha(Path(p))
                    for p in (
                        __file__,
                        calibrate.__file__,
                        comparisons.__file__,
                        order_bound.__file__,
                    )
                },
                **controls(),
            },
            verify,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))
