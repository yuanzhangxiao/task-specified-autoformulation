"""Joint process activity and net target-participant interaction on fitted knots."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.flow_verifier.actors import Realization


def active(r: Realization, path: list[str], names) -> np.ndarray:
    """Same activity convention as the mathematical verifier, per knot."""
    v = r.activity
    mask = np.ones_like(v.points[path[-1]], dtype=bool)
    for e in pairwise(path):
        if e not in r.profile.active:
            return np.zeros_like(mask)
        x = np.abs(v.slopes[e])
        mask &= x > max(1e-10, 1e-7 * float(x.max()))
    for n in names:
        mask &= v.points[n] > 0
    return mask


def elasticity(shape: str, x, w):
    """Return x times the derivative of a transformed factor, including at x=0."""
    if shape == "sat":
        return x * w / (w + np.abs(x)) ** 2
    if shape in ("hill", "inhibit"):
        v = 2 * (x * w) ** 2 / (x * x + w * w) ** 2
        return v if shape == "hill" else -v
    if shape == "sin":
        return (x / w) * np.cos(x / w)
    if shape == "tanh":
        ratio = np.exp(-2 * np.abs(x / w))
        return 4 * (x / w) * ratio / (1 + ratio) ** 2
    if shape == "log":
        return x / np.hypot(x, w)
    raise ValueError("Unexpected nonlinearity")


def effects(term: graph.Flow, w, g, values, actor: str, target: str) -> np.ndarray:
    """Mixed finite contrast and corresponding shift in local actor sensitivity.

    For product terms, subtract the zero-face values factor by factor, grouping
    repeated variables. Avoid subtracting nearly equal full right-hand sides.
    The second row has the same units, as the derivative is multiplied by a.
    """
    args = term.factors
    out = np.zeros((2, len(values[target])), dtype=np.longdouble)
    if not {actor, target} <= set(args):
        return out
    out[0] = float(g)
    for k in (actor, target, *sorted(set(args) - {actor, target})):
        x = np.asarray(values[k], dtype=np.longdouble)
        special = args[0] == k and term.shape != "level"
        n = args.count(k) - int(special)
        h = x**n
        if special:
            w = np.longdouble(w)
            v = integrate.shape(term.shape, x, w, lib=np) * h
            diff = v
            if term.shape == "inhibit" and n == 0 and k in (actor, target):
                diff = -integrate.shape("hill", x, w, lib=np)
            d = n * v + elasticity(term.shape, x, w) * h if k == actor else None
        else:
            diff = h
            d = n * h if k == actor else None
        if k == actor:
            out[1] = out[0] * d
        else:
            out[1] *= diff
        out[0] *= diff
    return out


def evaluate(r: Realization, path: list[str], terms: list, sign: int):
    """Both contrasts must have the expected direction on a common active path.

    This is a numerical diagnostic at observed contexts. The extensions to zero
    are algebraic probes, even when the boundary cannot be reached dynamically.
    """
    actor, target = path[-2:]
    vals = r.activity.points
    amplitude = max(float(np.ptp(vals[target])), 1e-8)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        local = [
            effects(f, w, g, vals, actor, target) * sign / amplitude
            for f, w, g, _ in terms
        ]
        total = np.sum(local, axis=0)
        level = np.sum(np.abs(local), axis=0)
    if not np.isfinite(total).all() or not np.isfinite(level).all():
        raise ArithmeticError("Nonfinite rate contrast")
    tol = fit.ACTIVE + 128 * np.finfo(float).eps * level
    mask = active(r, path, (actor, target))
    positive = mask & (total > tol).all(axis=0)
    opposite = mask & (total < -tol).any(axis=0)
    valid = positive & ~np.any(opposite)
    peak = [float(max(0, np.max(v[mask], initial=0))) for v in total]
    adverse = [float(max(0, np.max(-v[mask], initial=0))) for v in total]
    report = {
        "direction": sign,
        "target_scale": amplitude,
        "activity_floor": fit.ACTIVE,
        "common_knots": int(mask.sum()),
        "aligned_knots": int(positive.sum()),
        "opposite_knots": int(opposite.sum()),
        "max_aligned": peak,
        "max_opposite": adverse,
    }
    return report, [valid & (v > fit.ACTIVE).all(axis=0) for v in local]
