"""Training-only time-zero order diagnostics for affine readouts."""

from __future__ import annotations

from itertools import combinations
from math import isfinite
from numbers import Real

import numpy as np

from autoformalism.research import cascade_disposal
from autoformalism.research.revision_search import MARGIN_SD

_RTOL = 64 * np.finfo(float).eps


def _array(values: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Require finite numeric inputs with representable pair differences."""
    raw = np.asarray(values)
    if raw.shape != shape or raw.dtype.kind not in "iuf":
        raise ValueError("Expected aligned numeric data")
    with np.errstate(over="ignore", invalid="ignore"):
        data = raw.astype(float)
        if not np.isfinite(data).all() or not np.isfinite(np.ptp(data, axis=0)).all():
            raise ValueError("Expected finite values and differences")
    return data


def _fraction(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or not 0 < value <= 1
    ):
        raise ValueError("Expected an order fraction in (0, 1]")
    return float(value)


def assess(
    ids: list[str],
    observed: np.ndarray,
    offset: np.ndarray,
    basis: np.ndarray,
    predicted: np.ndarray,
    *,
    fraction: float = 0.5,
) -> dict:
    """Separate fitted order errors from obstructions for all nonnegative gains.

    For fixed initial rows, the model is offset + basis @ gains. If every
    basis difference is nonpositive, no gain choice can increase the pair's
    predicted gap above its offset difference. A positive basis difference,
    however small, precludes this proof. Absence of a witness leaves joint
    feasibility open. Changing initializers or basis values requires a new check.

    Counts include every distinguishable event pair. Identical observations,
    offsets and basis rows share one witness. Tolerances cover roundoff only.
    """
    n = len(ids)
    if (
        not n
        or any(
            not isinstance(k, str) or not k.startswith("train_") or not k[6:]
            for k in ids
        )
        or len(set(ids)) != n
    ):
        raise ValueError("Expected distinct training event IDs")
    fraction = _fraction(fraction)
    y, c, p = (_array(v, (n,)) for v in (observed, offset, predicted))
    if np.ndim(basis) != 2:
        raise ValueError("Expected a matrix of gain columns")
    b = _array(basis, (n, np.shape(basis)[1]))
    groups: dict[tuple, list[int]] = {}
    for i in sorted(range(n), key=ids.__getitem__):
        groups.setdefault((y[i], c[i], *b[i]), []).append(i)

    pairs = unique_pairs = reversals = misses = impossible = strict = 0
    witnesses = []
    for left, right in combinations(groups.values(), 2):
        high, low = sorted((left, right), key=lambda g: -y[g[0]])
        hi, lo = high[0], low[0]
        gap = y[hi] - y[lo]
        if gap <= _RTOL * max(abs(y[hi]), abs(y[lo])):
            continue
        required = fraction * gap
        diffs = p[high, None] - p[low]
        tol = _RTOL * np.maximum(np.abs(p[high, None]), np.abs(p[low]))
        pairs += diffs.size
        unique_pairs += 1
        reversals += int(np.count_nonzero(diffs <= tol))
        misses += int(np.count_nonzero(diffs + tol < required))

        ceiling = c[hi] - c[lo]
        order_impossible = bool(ceiling <= 0)
        slack = _RTOL * max(abs(c[hi]), abs(c[lo]), required)
        if np.any(b[hi] > b[lo]) or (
            not order_impossible and ceiling + slack >= required
        ):
            continue
        impossible += diffs.size
        strict += diffs.size if order_impossible else 0
        witnesses.append(
            {
                "higher_ids": [ids[i] for i in high],
                "lower_ids": [ids[i] for i in low],
                "pairs": diffs.size,
                "observed_gap": float(gap),
                "required_gap": float(required),
                "offset_gap": float(ceiling),
                "basis_gap": (b[hi] - b[lo]).tolist(),
                "predicted_gap_min": float(diffs.min()),
                "predicted_gap_max": float(diffs.max()),
                "order_impossible": order_impossible,
            }
        )
    return {
        "scope": "time_zero_fixed_offset_and_basis_nonnegative_gains",
        "fraction": fraction,
        "pairs": pairs,
        "unique_pairs": unique_pairs,
        "reversed_or_tied": reversals,
        "margin_misses": misses,
        "impossible_pairs": impossible,
        "impossible_orders": strict,
        "witnesses": witnesses,
    }


def _facets(rows: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retain the strongest bound for each identical normalized direction."""
    norms = np.max(np.abs(rows), axis=1)
    active = norms > 0
    if np.any(bounds[~active] > 0):
        raise ArithmeticError("Initial order cannot be met by identical gain rows")
    directions, inverse = np.unique(
        rows[active] / norms[active, None], axis=0, return_inverse=True
    )
    limits = np.full(len(directions), -np.inf)
    np.maximum.at(limits, inverse, bounds[active] / norms[active])
    return directions, limits


def fit_ordered(
    design: np.ndarray,
    observed: np.ndarray,
    offset: np.ndarray,
    sd: float,
    caps: np.ndarray,
    *,
    fraction: float = 0.5,
) -> np.ndarray:
    """Fit nonnegative gains at one frozen upstream solution and lag.

    Rows are flattened training events, then optional intervention removals.
    Only post-initial training residuals enter the objective and event caps.
    Factual samples must exceed the fixed offset and removals must exceed zero
    by the same safety margin. The initial order is an experimental constraint.
    An unresolved solve does not establish infeasibility.
    """
    fraction = _fraction(fraction)
    if (
        isinstance(sd, bool)
        or not isinstance(sd, Real)
        or not isfinite(sd)
        or sd <= 0
        or np.ndim(design) != 2
        or np.ndim(observed) != 2
    ):
        raise ValueError("Expected a positive scale, design and observation matrices")
    events, width = np.shape(observed)
    samples, gains = np.shape(design)
    n = events * width
    if not events or width < 2 or samples < n or not gains:
        raise ValueError("Expected initial and later samples and gain columns")
    design = _array(design, (samples, gains))
    observed = _array(observed, (events, width))
    offset = _array(offset, (samples,))
    caps = _array(caps, (events,))
    if np.any(caps < 0):
        raise ValueError("Expected nonnegative event budgets")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        idx = np.arange(n).reshape(events, width)
        use = idx[:, 1:].ravel()
        a = design[use] / sd
        y = (observed[:, 1:].ravel() - offset[use]) / sd
        first = observed[:, 0]
        gap = first[:, None] - first
        distinct = gap > _RTOL * np.maximum(np.abs(first[:, None]), np.abs(first))
        hi, lo = (idx[i, 0] for i in np.where(distinct))
        required = fraction * gap[distinct]
        rows = design[hi] - design[lo]
        bounds = required - (offset[hi] - offset[lo])
        # Leave numerical headroom where the gains must supply a positive gap.
        order, limits = _facets(rows, bounds + (bounds > 0) * (1e-8 * sd))
        floor = np.r_[offset[:n], np.zeros(samples - n)] + MARGIN_SD * sd
        constraints = np.vstack((design, np.eye(gains), order))
        rhs = np.r_[floor - offset, np.zeros(gains), limits]
        try:
            solution, _ = cascade_disposal.solve(a, y, constraints, rhs, caps)
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            raise ArithmeticError("Unresolved ordered readout") from exc

        # Independent checks in output units include all original pair rows.
        x = np.maximum(solution, 0)
        prediction = offset + design @ x
        error = (prediction[use] - observed[:, 1:].ravel()) / sd
        losses = np.mean(error.reshape(events, -1) ** 2, axis=1)
        tol = _RTOL * np.maximum(np.abs(prediction[hi]), np.abs(prediction[lo]))
        if (
            not np.isfinite(prediction).all()
            or np.any(prediction < floor - 1e-8)
            or np.any(losses > caps + 2e-8)
            or np.any(prediction[hi] - prediction[lo] + tol < required)
        ):
            raise ArithmeticError(
                "Ordered readout failed independent feasibility check"
            )
        return x
