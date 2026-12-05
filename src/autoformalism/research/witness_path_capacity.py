"""Fitting-event contrast diagnostics for shared direct and delayed product gains."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, pairwise
from math import fsum

import numpy as np
from scipy.optimize import linprog

from autoformalism.research import construction_affine_family_consistency as affine
from autoformalism.research import witness_term_nomination as nomination
from autoformalism.research.scalar_family_screen import _samples


@dataclass
class Contrast:
    """One measured linear combination whose affine initial and forcing parts cancel."""

    rows: dict
    weights: dict[str, Fraction]
    time: np.ndarray
    observed: np.ndarray
    extrema: tuple[int, int]

    @property
    def norm(self):
        return float(sum(abs(w) for w in self.weights.values()))


def prepare_contrast(fitting: list[dict], target: str, witness: dict) -> Contrast:
    """Verify the measured contrast and its assumptions on the supplied fitting rows."""
    rows = {r["id"]: r for r in fitting}
    weights = {k: Fraction(w) for k, w in witness["weights"].items()}
    if (
        len(rows) != len(fitting)
        or not all(k.startswith("train_") for k in rows)
        or not weights
        or not weights.keys() <= rows.keys()
        or any(w == 0 for w in weights.values())
        or sum(weights.values()) != 0
    ):
        raise ValueError("Require distinct training events and cancelling weights")
    members = {k: rows[k] for k in weights}
    first = next(iter(members.values()))
    times = _samples(first["time"])
    names = set(first["supplied"])
    if len(times) < 2 or any(a >= b for a, b in pairwise(times)):
        raise ValueError("Need positive time intervals")
    weighted = [Fraction(0)] * len(times)
    inputs = {name: weighted.copy() for name in names}
    for k, row in members.items():
        if _samples(row["time"]) != times or set(row["supplied"]) != names:
            raise ValueError("Nonmatching histories or time grid")
        terms = [(weighted, row["targets"][target])]
        terms.extend((inputs[name], row["supplied"][name]) for name in names)
        for total, series in terms:
            values = _samples(series)
            if len(values) != len(times):
                raise ValueError("Expected complete histories")
            for i, val in enumerate(values):
                total[i] += weights[k] * val
    if weighted[0] or any(any(trace) for trace in inputs.values()):
        raise ValueError("Affine initial value or input history does not cancel")
    idx = witness["index"]
    if (
        not 0 <= idx < len(times)
        or weighted[idx] != Fraction(witness["weighted_output_residual"])
        or Fraction(witness["time"]) != times[idx]
    ):
        raise ValueError("Witness differs from fitting observations")
    extrema = (weighted.index(min(weighted)), weighted.index(max(weighted)))
    return Contrast(
        members, weights, np.asarray(times, float), np.asarray(weighted, float), extrema
    )


def _observed_extrema(c: Contrast):
    return [
        {"index": i, "time": float(c.time[i]), "observed": float(c.observed[i])}
        for i in c.extrema
    ]


def _signs(c: Contrast, curve, tol: float):
    lo, hi = c.extrema
    if not c.observed[lo] < 0 < c.observed[hi]:
        return None
    return bool(curve[lo] < -tol and curve[hi] > tol)


def realized(c: Contrast, forecasts: dict) -> dict:
    """Measure the fitted contrast at both observed extrema and across the full grid."""
    predictions = []
    for k, w in c.weights.items():
        x = np.asarray(forecasts[k], dtype=float)
        if x.shape != c.time.shape or not np.isfinite(x).all():
            raise ValueError("Expected one complete finite forecast per witness event")
        predictions.append(float(w) * x)
    estimate = np.array([fsum(col) for col in zip(*predictions, strict=True)])
    err = abs(estimate - c.observed)
    tol = (
        64
        * np.finfo(float).eps
        * max(1.0, float(np.max(np.sum(np.abs(predictions), axis=0))))
    )
    return {
        "reversal_reproduced": _signs(c, estimate, tol),
        "extrema": [
            row | {"predicted": float(estimate[row["index"]])}
            for row in _observed_extrema(c)
        ],
        "contrast_error_at_extrema": [float(err[i]) for i in c.extrema],
        "max_contrast_error": float(np.max(err)),
        "numerical_sign_tolerance": float(tol),
        "weight_l1": c.norm,
    }


def fitted_reversal(fitting, target, witness, forecasts):
    """Audit a single model on a registered fitting witness."""
    return realized(prepare_contrast(fitting, target, witness), forecasts)


def _dual_bound(rows, rhs, error_rows, active):
    """Find nonnegative multipliers cancelling every gain on the active faces.

    The inequalities are rows*gains <= rhs + error_rows*epsilon. Multiplying and
    summing eliminates all gains, giving epsilon >= -sum(lambda*rhs) when the
    multipliers carry unit weight on the error rows.
    """
    sample = sorted(set(map(int, active)))
    best = Fraction(0)
    support = []
    for size in range(1, min(rows.shape[1] + 1, len(sample)) + 1):
        for idx in combinations(sample, size):
            equations = [
                [Fraction(rows[i, j]) for i in idx] for j in range(rows.shape[1])
            ]
            for vec in affine._null_vectors(equations, size):
                if min(vec) < 0 < max(vec):
                    continue
                vec = list(map(abs, vec))
                norm = sum(v for i, v in zip(idx, vec, strict=True) if error_rows[i])
                if not norm:
                    continue
                bound = (
                    -sum(v * Fraction(rhs[i]) for i, v in zip(idx, vec, strict=True))
                    / norm
                )
                if bound > best:
                    best = bound
                    support = [
                        {
                            "constraint_index": i,
                            "multiplier_exact": str(v / norm),
                            "signed_response": rows[i].tolist(),
                            "rhs": float(rhs[i]),
                            "error_row": bool(error_rows[i]),
                        }
                        for i, v in zip(idx, vec, strict=True)
                        if v
                    ]
    return float(best), support


def _possible(c, x):
    """Supply replayable strict-sign gains for the tabulated extrema or abstain."""
    i, j = c.extrema
    if not c.observed[i] < 0 < c.observed[j]:
        return None, None
    left, right = _samples(x[i]), _samples(x[j])
    if not any(left) or not any(right):
        return False, None
    # Rank two realizes arbitrary values at the two extrema. At rank one the
    # two nonzero rows must point in opposite directions to realize a reversal.
    det = left[0] * right[1] - left[1] * right[0] if len(left) == 2 else 0
    if det:
        lo, hi = Fraction(c.observed[i]), Fraction(c.observed[j])
        gains = [
            (lo * right[1] - hi * left[1]) / det,
            (left[0] * hi - right[0] * lo) / det,
        ]
    else:
        k = next(k for k, v in enumerate(left) if v)
        if left[k] * right[k] >= 0:
            return False, None
        gains = [Fraction(0)] * len(left)
        gains[k] = Fraction(c.observed[i]) / left[k]
    # Tiny numerical distinctions between two near-collinear channels can yield
    # enormous opposing gains. Require the reported float gains to replay safely.
    gains = np.asarray(gains, float)
    ext = x[[i, j]]
    tol = 64 * np.finfo(float).eps * max(1.0, float(np.max(abs(ext) @ abs(gains))))
    lo, hi = ext @ gains
    if not np.isfinite([*gains, lo, hi, tol]).all() or not lo < -tol < tol < hi:
        return None, None
    return True, gains.tolist()


def _profile(c: Contrast, x: np.ndarray, *, guided: bool = False) -> dict:
    """Bracket the two-gain minimax objective using primal and dual witnesses."""
    y = c.observed
    scale = np.max(abs(x), axis=0)
    scale[scale == 0] = 1.0
    lhs = np.vstack([x, -x])
    rhs = np.r_[y, -y]
    relaxed = np.ones(len(lhs), dtype=bool)
    possible, sign_gains = _possible(c, x)
    if guided:
        if possible is not True:
            return {"status": "unavailable", "reversal_possible": possible}
        signs = np.sign(y[list(c.extrema)])
        extra = -signs[:, None] * x[list(c.extrema)]
        lhs = np.vstack([lhs, extra])
        rhs = np.r_[rhs, -abs(y[list(c.extrema)]) / 2]
        relaxed = np.r_[relaxed, [False, False]]
    constraints = np.column_stack([lhs / scale, -relaxed.astype(float)])
    opt = linprog(
        [*([0.0] * x.shape[1]), 1.0],
        A_ub=constraints,
        b_ub=rhs,
        bounds=[(None, None)] * x.shape[1] + [(0.0, None)],
        method="highs",
    )
    if not opt.success:
        return {"status": "optimizer_unresolved", "message": str(opt.message)}
    gains = opt.x[:-1] / scale
    curve = x @ gains
    if guided and any(extra @ gains > rhs[-2:]):
        # Raise both signed amplitudes by a common factor to replay the inequality.
        ratio = max(rhs[-2:] / (extra @ gains))
        if np.min(-extra @ gains) <= 0 or not np.isfinite(ratio):
            return {"status": "guided_primal_unresolved"}
        gains *= ratio * (1 + 1e-10)
        curve = x @ gains
        if any(extra @ gains > rhs[-2:]):
            return {"status": "guided_primal_unresolved"}
    worst = int(np.argmax(abs(y - curve)))
    error = float(abs(y[worst] - curve[worst]))
    nonzero = np.flatnonzero(abs(opt.ineqlin.marginals) > 0)
    # An extreme dual solution uses at most d+1 knots. Degenerate bases can
    # contain additional tiny marginals; retain a bounded set for exact replay.
    active = sorted(nonzero, key=lambda k: -abs(opt.ineqlin.marginals[k]))[
        : 2 * x.shape[1] + 3
    ]
    lower, support = _dual_bound(lhs, rhs, relaxed, active)
    tol = 1e-8 * max(1.0, float(np.max(abs(y))), error)
    if abs(error - lower) > tol:
        raise ArithmeticError(
            "Could not verify the minimax optimum on tabulated responses"
        )
    sign_tol = (
        64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(x) @ abs(gains))))
    )
    return {
        "status": "verified",
        "worst_time": float(c.time[worst]),
        "worst_index": worst,
        "contrast_error_floor": error,
        "per_observation_error_floor": lower / c.norm,
        "dual_lower_bound": lower,
        "duality_gap": abs(error - lower),
        "support": support,
        "attaining_gains": gains.tolist(),
        "reversal_possible": possible,
        "sign_gains": sign_gains,
        "minimax_reversal_reproduced": _signs(c, curve, sign_tol),
        "minimax_at_extrema": [float(curve[i]) for i in c.extrema],
    }


def capacity_audit(fitting, target, term, witness, feedback, decay):
    """Measure what a nominated product can explain at two registered F-derived rates.

    Gains are free for this contrast calculation. Other event/shape constraints can
    only worsen its minimax error. The LP bracket applies to the numerical responses.
    """
    from autoformalism.research.witness_memory_product import response_columns

    c = prepare_contrast(fitting, target, witness)
    left, right = term["inputs"]
    ca, cb = map(Fraction, term["centers"])
    traces = {
        k: nomination._product(
            tuple(v - ca for v in _samples(r["supplied"][left])),
            tuple(v - cb for v in _samples(r["supplied"][right])),
        )
        for k, r in c.rows.items()
    }
    vec, _ = nomination._prefix(
        traces,
        witness | {"index": len(c.time) - 1},
        {k: r["time"] for k, r in c.rows.items()},
    )
    columns = response_columns(
        c.time, np.asarray(vec, float).reshape(-1, 3), feedback, decay
    )
    return {
        "feedback": float(feedback),
        "decay": float(decay),
        "term": term,
        "weight_l1": c.norm,
        "extrema": _observed_extrema(c),
        "guided_joint": _profile(c, columns, guided=True),
        "paths": {
            name: _profile(c, columns[:, idx])
            for name, idx in (("direct", [0]), ("memory", [1]), ("joint", [0, 1]))
        },
    }
