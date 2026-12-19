"""Bound a continuous-parameter Bayes comparison including the unsearched tail."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    diagnosis_controls,
    mechanism_controls,
    search_certificate,
    specification_contrast,
)
from scripts.run_public_cstr_discovery import checkpoint


def log_ratios(
    residuals: np.ndarray, centers: np.ndarray, radii: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bound all Gaussian log likelihood ratios with whitened forecast boxes.

    residuals are observations minus the reference forecast. Each cell
    contains displacements from that reference in center +/- radius.
    """
    y, c, r = (np.asarray(x, float) for x in [residuals, centers, radii])
    if (
        any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in (y, c, r))
        or c.shape != r.shape
        or y.shape[1] != c.shape[1]
        or (r < 0).any()
    ):
        raise ValueError("Need finite aligned boxes and nonnegative radii")
    at_center = y @ c.T - (c * c).sum(axis=1) / 2
    spread = abs(y) @ r.T + (abs(c) * r).sum(axis=1)
    # Conservative floating-point padding for the dot products.
    spread += (
        64
        * np.finfo(float).eps
        * c.shape[1]
        * (1 + (y * y).sum(axis=1)[:, None] + ((abs(c) + r) ** 2).sum(axis=1))
    )
    return at_center - spread - (r * r).sum(axis=1) / 2, at_center + spread


def _boxes(times: np.ndarray, rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The control alone supplies these enclosures for a unit step on [1,4)."""
    w = specification_contrast.whiten(
        times, np.eye(len(times)), mechanism_controls.SIGMA, mechanism_controls.LENGTH
    )

    def decay(t):
        dt = np.maximum(0, times - t)
        finite = np.exp(-rates[:, None] * dt)
        return np.vstack([finite, dt == 0])

    a, b = decay(1), decay(4)
    # Both exponentials are decreasing with the rate, including at infinity.
    lower, upper = b[1:] - a[:-1], b[:-1] - a[1:]
    direct = ((times >= 1) & (times < 4)).astype(float)
    mid = ((lower + upper) / 2 - direct) @ w.T
    radius = ((upper - lower) / 2) @ abs(w.T) + 1e-13
    return tuple(
        np.hstack([h * m for h in diagnosis_controls.DESIGNS["AB"]])
        for m in (mid, radius)
    )


def experiment(n: int = 6000, divisions: int = 128) -> list[dict]:
    """Repeat the fast-memory control with a continuous prior over every rate >= 0.5."""
    if type(n) is not int or type(divisions) is not int or min(n, divisions) < 1:
        raise ValueError("Expected a positive sample and cell count")
    m = mechanism_controls
    t = m.TIME
    heights = diagnosis_controls.DESIGNS["AB"]
    rng = np.random.default_rng(diagnosis_controls.SEED + 2)
    chol = np.linalg.cholesky(m.SIGMA**2 * np.exp(-abs(t[:, None] - t) / m.LENGTH))
    pair = np.array([[0, 1, 60, 0], [1, 0, 0, 0]])
    errors = []
    for h in heights:
        hidden, direct = m._means(pair, h)
        errors.append(hidden - direct + rng.standard_normal((n, len(t))) @ chol.T)
    # Twelve doublings cover a finite prefix. Include [2048, infinity)
    # as one interval, so the guarantee has no truncation error.
    rates = 0.5 * 2 ** (np.arange(12 * divisions + 1) / divisions)
    out = []
    for design, keep in [
        ("complete", np.ones_like(t, bool)),
        ("without_switches", (t != 1) & (t != 4)),
    ]:
        c, r = _boxes(t[keep], rates)
        y = np.hstack(
            [
                specification_contrast.whiten(
                    t[keep], err[:, keep].T, m.SIGMA, m.LENGTH
                ).T
                for err in errors
            ]
        )
        powers = [0.25, 0.5, 1.0, 2.0]
        bounds = {b: [] for b in powers}
        for start in range(0, n, 256):
            low, high = log_ratios(y[start : start + 256], c, r)
            for beta in powers:
                tail = (rates[0] / rates) ** beta
                log_prior = np.log(-np.diff(np.r_[tail, 0.0]))
                log_low, log_high = (
                    logsumexp(ll + log_prior, axis=1) for ll in (low, high)
                )
                q = np.logaddexp(0, log_low) - np.log(2)
                limits = np.column_stack([high.max(axis=1), np.zeros(len(q))])
                keep = search_certificate.retain_cells(q, limits, 0.05)
                bounds[beta].append(
                    np.column_stack([expit(log_low), expit(log_high), keep])
                )
        for beta in powers:
            lo, hi, memory, direct = np.vstack(bounds[beta]).T
            out.append(
                {
                    "design": design,
                    "exponent": beta,
                    "n": n,
                    "cells": len(rates),
                    "mass_above_32": float((0.5 / 32) ** beta),
                    "median_interval": [float(np.median(v)) for v in (lo, hi)],
                    "max_width": float((hi - lo).max()),
                    "excluded_memory": int((memory == 0).sum()),
                    "excluded_direct": int((direct == 0).sum()),
                    "review": int((hi <= 0.05).sum()),
                    "undecided": int(((lo <= 0.05) & (hi > 0.05)).sum()),
                }
            )
    return out


def run(root: Path) -> dict:
    """Bind simulation inputs and reuse a sealed computation on resume."""
    files = [
        __file__,
        diagnosis_controls.__file__,
        mechanism_controls.__file__,
        specification_contrast.__file__,
        search_certificate.__file__,
    ]
    plan = sealed_write(
        root / "plan.json",
        {
            "code": {Path(f).name: content_hash(Path(f).read_text()) for f in files},
            "runtime": _runtime(),
        },
    )
    key = plan["artifact_sha256"]
    rows = checkpoint(root, "control", key, experiment)
    return sealed_write(root / "results.json", {"plan": key, "rows": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    with _lock(args.root):
        for row in run(args.root)["rows"]:
            print(row)
