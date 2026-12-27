"""Measure and qualify a perturbation. No scientific grade is assigned here."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.process_evidence import optimize

from . import directions, variations
from .system import System

OBSERVED = ("direct", "local", "via", "clamped")
RELEASED = ("free", "frozen", "contrast")
MESH = 1e-5
MAX_FACTOR = 8
FLOOR = 1e-10


def changes(a, b):
    """Maximum mismatch normalized per response. Never compare unlike units."""
    diff = np.max(np.abs(a - b), axis=-1)
    return diff / np.maximum(1.0, np.max(np.abs(b), axis=-1))


def summary(a, b, sizes):
    """Signs on future knots only. Count time reversal within each schedule."""
    n = int(sum(sizes))
    if (
        a.shape != b.shape
        or a.shape != (n + len(sizes),)
        or min(sizes) <= 0
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Nonfinite or unaligned diagnostic")
    mismatch = float(changes(a, b))
    peak = float(np.max(np.abs(b[:n])))
    floor = max(FLOOR, 128 * np.finfo(float).eps * peak)
    check = 2 * np.abs(a[:n] - b[:n]) + floor
    inc = b[:n] > check
    dec = b[:n] < -check
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    counts = [np.add.reduceat(z.astype(int), starts) for z in (inc, dec)]
    event_signs = (counts[0] > 0).astype(int) + 2 * (counts[1] > 0)
    names = ["quiet", "positive", "negative", "mixed"]
    kind = names[int(np.any(inc)) + 2 * int(np.any(dec))]
    if mismatch > MESH:
        kind = "unresolved"
    return {
        "direction": kind,
        "positive": int(inc.sum()),
        "negative": int(dec.sum()),
        "other": n - int(inc.sum()) - int(dec.sum()),
        "event_counts": dict(
            zip(names, np.bincount(event_signs, minlength=4).tolist(), strict=True)
        ),
        "min": float(b[:n].min()),
        "max": float(b[:n].max()),
        "peak": peak,
        "mesh": mismatch,
        "floor": floor,
    }


@dataclass(frozen=True)
class Pair:
    coarse: variations.Trace
    fine: variations.Trace
    original_loss: float
    steps: int
    discrepancy: float


def checked(s: System, data, expected: float) -> Pair:
    """Reproduce the deployment loss first. No tuning of any fit or simulation."""
    steps = s.fine
    high = variations.integrate(s, steps)
    loss = optimize.score(data, high.predictions, [])[0]
    if not np.isfinite(loss) or not np.isclose(
        loss, expected, rtol=1.0e-8, atol=1.0e-10
    ):
        raise ValueError(f"Training loss mismatch ({loss} vs {expected})")
    while True:
        low = high
        steps *= 2
        high = variations.integrate(s, steps)
        delta = max(
            float(changes(getattr(low, n), getattr(high, n)).max())
            for n in ("predictions", *OBSERVED, *RELEASED)
        )
        if delta <= MESH or steps >= MAX_FACTOR * s.fine:
            return Pair(low, high, float(loss), steps, delta)


def _certificate(exact, source, target, domain):
    pair = exact[source, target]
    proof = domain.path(source, target) if domain is not None else None
    return pair | {"invariant": proof}


def _match(bounds, stats):
    """Flag inconsistent signs rather than overriding the computed evidence."""
    conflict = stats["direction"] != "unresolved" and (
        (bounds in {"zero", "positive", "nonnegative"} and stats["negative"])
        or (bounds in {"zero", "negative", "nonpositive"} and stats["positive"])
    )
    if conflict:
        raise ArithmeticError("Analytic and numerical signs disagree")


def _agreement(cert: dict, metrics: dict):
    if cert["invariant"] is not None:
        for part, key in (("direct", "direct"), ("memory", "via"), ("memory", "local")):
            _match(cert["invariant"][part], metrics[key])
    if "kernel" in cert:
        _match(cert["kernel"]["global"], metrics["via"])
        # At lag zero a delayed path can have no instantaneous contribution.
        if cert["kernel"]["order"] != 0:
            _match("zero", metrics["local"])


def report(s: System, pair: Pair, bound: directions.Bounds | None):
    """Query all source-target combinations under the same intervention."""
    exact = directions.algebraic_tests(s)
    rows = []
    a = {k: getattr(pair.coarse, k) for k in (*OBSERVED, *RELEASED)}
    b = {k: getattr(pair.fine, k) for k in (*OBSERVED, *RELEASED)}
    for i, source in enumerate(s.sources):
        for j, target in enumerate(s.y):
            cert = _certificate(exact, source, target, bound)
            fields = {
                name: summary(a[name][j, i], b[name][j, i], s.sizes)
                for name in OBSERVED
            }
            if i >= s.measured:
                idx = i - s.measured
                fields.update(
                    {
                        name: summary(a[name][j, idx], b[name][j, idx], s.sizes)
                        for name in RELEASED
                    }
                )
                # Negative when the internal contribution opposes the response
                # produced with the hidden trajectory at its original values.
                fields["alignment"] = summary(
                    a["frozen"][j, idx] * a["contrast"][j, idx],
                    b["frozen"][j, idx] * b["contrast"][j, idx],
                    s.sizes,
                )
            _agreement(cert, fields)
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "certificate": cert,
                    "measurements": fields,
                }
            )
    return {
        "endpoint": "rate" if s.measured else "level",
        "starts": s.sizes.size,
        "samples": int(s.sizes.sum()),
        "states": s.x.numel(),
        "hidden": s.z,
        "training": pair.original_loss,
        "steps": pair.steps,
        "max_discrepancy": pair.discrepancy,
        "orthant": ({k: sorted(v) for k, v in bound.domain.items()} if bound else {}),
        "pairs": rows,
    }
