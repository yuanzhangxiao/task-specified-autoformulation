"""Registered synthetic unit-conversion sensitivity check, independent of fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash

from . import locks, precision

SEED = 15561219
READINGS = 96


def _data(i):
    rng = np.random.default_rng([SEED, i])
    a, b, c, d = rng.normal(size=(4, READINGS))
    y = 2 * a - 0.625 * b + 1.0
    for name, raw in (
        ("affine", [a, b, y]),
        ("exact_copy", [a, b, y, a]),
        ("almost_constant", [a, b, 1.0 + 1e-15 * c]),
        ("resolved", [a, b, y + 1e-8 * c]),
        ("independent", [a, b, c, d]),
    ):
        scales = 10.0 ** rng.integers(-12, 13, size=len(raw))
        if name == "exact_copy":
            scales[-1] = scales[0]
        yield name, np.column_stack(raw) * scales


def _trial(i):
    results = {}
    for key, x in _data(i):
        dist = precision.distances(x)
        # Check on well-scaled arrays without reusing any exact projections.
        unit = x / np.linalg.norm(x, axis=0)
        largest = 0.0
        adjusted = 0.0
        # A nearly constant column may be lost to the SVD rank cutoff.
        # Translate before rescaling and cross-check both implementations.
        centered = x - x[0]
        centered /= np.maximum(1e-100, np.linalg.norm(centered, axis=0))
        for j, sq in enumerate(dist):
            if sq <= precision.TOLERANCE**2:
                continue
            z = np.column_stack((np.ones(len(x)), np.delete(unit, j, axis=1)))
            fitted = z @ np.linalg.lstsq(z, unit[:, j], rcond=None)[0]
            largest = max(
                largest,
                abs(float(np.linalg.norm(unit[:, j] - fitted)) - np.sqrt(float(sq))),
            )
            w = np.column_stack((np.ones(len(x)), np.delete(centered, j, axis=1)))
            pred = w @ np.linalg.lstsq(w, unit[:, j], rcond=None)[0]
            adjusted = max(
                adjusted, abs(np.linalg.norm(unit[:, j] - pred) - np.sqrt(float(sq)))
            )
        results[key] = {
            "signals": len(dist),
            "exact": sum(d == 0 for d in dist),
            "flagged": sum(d <= precision.TOLERANCE**2 for d in dist),
            "resolved_residual_error": float(largest),
            "shifted_error": float(adjusted),
        }
    return results


def run(root: Path, designs: int = 64):
    if type(designs) is not int or designs < 1:
        raise ValueError("At least one design required")
    with _lock(root):
        revision = locks.revision("precision", "precision_study")
        pin = locks.pin(
            root, {"designs": designs, "seed": SEED, "readings": READINGS}, revision
        )
        all_rows = [
            locks.stage(
                root, "design-" + str(i), content_hash([pin, i]), lambda n=i: _trial(n)
            )
            for i in range(designs)
        ]
        output = {}
        for name in all_rows[0]:
            rows = [r[name] for r in all_rows]
            summary = {
                key: sum(r[key] for r in rows)
                for key in ("exact", "flagged", "signals")
            }
            summary["max_error"] = max(r["resolved_residual_error"] for r in rows)
            summary["max_shifted_error"] = max(r["shifted_error"] for r in rows)
            output[name] = summary
        if locks.revision("precision", "precision_study") != revision:
            raise ValueError("Changed procedure")
        return sealed_write(
            root / "summary.json",
            {"plan": pin, "cases": output, "replay": content_hash(all_rows)},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(run(parser.parse_args().root))
