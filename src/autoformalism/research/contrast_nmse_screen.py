"""Lower bounds on equal-event forecast NMSE using an aligned training contrast.

For event j let w_j be its contrast weight, n_j its *total* number of scored
samples, and s_j its error scale. With J events in the objective, a proved
absolute contrast error l_t at distinct measured times gives the bound

    mean_event_NMSE >= sum_t l_t**2 / (J * sum_j w_j**2 * n_j * s_j**2).

This is Cauchy-Schwarz applied at each time and then summed. The conversion
is independent of the model. The optional two-gain provider below obtains l_t
from the observed positive and negative extrema, conditional on an exact linear
contrast with known cancellation of all other terms. Its guarantee concerns the
tabulated forward map. It does not bound ODE integration or measurement errors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np

from autoformalism.research.ordered_driver_certificate import _lower

# The fitting replay allows 1e-8 relative slack and uses float thresholds.
FIT_MARGIN_SLACK = 1e-8 + 8 * np.finfo(float).eps
INVALID = (
    ValueError,
    TypeError,
    OverflowError,
    ZeroDivisionError,
    np.linalg.LinAlgError,
)


def _number(value) -> Fraction:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, str)):
        raise ValueError("Expected a finite real number or rational weight")
    if isinstance(value, np.floating):
        if value.dtype.itemsize > 8:
            raise ValueError("Unsupported extended precision")
        value = float(value)
    if isinstance(value, Integral):
        return Fraction(int(value))
    return Fraction(value)


def _count(value):
    if (
        not isinstance(value, Integral)
        or isinstance(value, (bool, np.bool_))
        or value <= 0
    ):
        raise ValueError("A scoring sample or event count is invalid")
    return int(value)


def _values_by_event(component, keys):
    if isinstance(component, Mapping):
        if set(component) != set(keys):
            raise ValueError("Witness event keys differ")
        return [component[k] for k in keys]
    if isinstance(component, (Real, str)):
        return [component] * len(keys)
    values = list(component)
    if len(values) != len(keys):
        raise ValueError("Mismatched number of witness events")
    return values


def _normalization(weights, event_count, scales, sample_counts, knots):
    if isinstance(weights, Mapping):
        ws = {k: _number(v) for k, v in weights.items()}
    else:
        ws = {i: _number(v) for i, v in enumerate(weights)}
    count = _count(event_count)
    if not knots or not ws or len(ws) > count or not any(ws.values()):
        raise ValueError("Invalid weighted contrast or fitting event count")
    sizes = [_count(v) for v in _values_by_event(sample_counts, ws)]
    scales = [_number(v) for v in _values_by_event(scales, ws)]
    if min(sizes) < knots or min(scales) <= 0:
        raise ValueError("Invalid full-event sample count or fitting scale")
    denominator = count * sum(
        (w * s) ** 2 * n for w, s, n in zip(ws.values(), scales, sizes, strict=True)
    )
    return ws, denominator


def _unresolved(reason: str) -> dict:
    return {
        "status": "unresolved",
        "reason": reason,
        "prune": False,
        "single_knot_nmse_lower_bound": None,
        "summed_nmse_lower_bound": None,
        "strongest_knot": None,
    }


def _verdict(errors, denominator, limit):
    """Report an outward-rounded aggregate over (sample index, error) pairs."""
    total = Fraction(0)
    largest = Fraction(0)
    strongest = None
    positive = 0
    for index, error in errors:
        if error < 0:
            raise ValueError("Expected nonnegative absolute-error certificates")
        if error:
            positive += 1
            total += error * error
        if error > largest:
            largest, strongest = error, index
    summed = _lower(total / denominator)
    single = _lower(largest**2 / denominator)
    return {
        "status": "bounded",
        "reason": None,
        "prune": bool(Fraction(summed) > limit),
        "single_knot_nmse_lower_bound": single,
        "summed_nmse_lower_bound": summed,
        "strongest_knot": strongest,
        "positive_error_knots": positive,
    }


def nmse_bounds_from_knot_errors(
    lower_errors,
    *,
    weights,
    fitting_event_count,
    fitting_scale,
    witness_sample_counts,
    nmse_limit=0.10,
) -> dict:
    """Convert proved lower errors at distinct scored knots to NMSE bounds.

    Supply the full scored-event lengths, even when the error certificates cover
    only part of a trajectory. A single bound on maximum error can be supplied
    by itself. It cannot be summed with bounds at potentially overlapping times.
    Scales and lengths may each be one shared value or one value per weight.
    """
    try:
        errors = tuple(map(_number, lower_errors))
        limit = _number(nmse_limit)
        if limit < 0:
            raise ValueError("Negative NMSE threshold")
        _, den = _normalization(
            weights,
            fitting_event_count,
            fitting_scale,
            witness_sample_counts,
            len(errors),
        )
        return _verdict(enumerate(errors), den, limit)
    except INVALID as exc:
        return _unresolved(str(exc))


@dataclass(frozen=True)
class Screen:
    """Precomputed one-sided prediction bounds for a fixed linear response table."""

    denominator: Fraction = Fraction(1)
    # At knot i, abs(error) >= max(0, fraction*slope - intercept).
    coordinates: tuple[tuple[int, Fraction, Fraction], ...] = ()
    reason: str | None = None

    def evaluate(self, fraction, *, nmse_limit=0.10) -> dict:
        """Screen a guided fit; fraction zero denotes the unguided control."""
        if self.reason is not None:
            return _unresolved(self.reason)
        try:
            share, limit = _number(fraction), _number(nmse_limit)
            if not 0 <= share <= 1 or limit < 0:
                raise ValueError(
                    "Expected fraction in [0,1] and nonnegative NMSE limit"
                )
            bounds = (
                (
                    (i, max(Fraction(0), share * slope - offset))
                    for i, slope, offset in self.coordinates
                )
                if share
                else ()
            )
            return _verdict(bounds, self.denominator, limit)
        except INVALID as exc:
            return _unresolved(str(exc))


def _weighted_response(responses, weights, knots):
    def matrix(data):
        x = np.asarray(data, dtype=object)
        if x.shape != (knots, 2):
            raise ValueError(
                "Expected two linear response columns on common fitting knots"
            )
        return [tuple(_number(v) for v in row) for row in x]

    if not isinstance(responses, Mapping):
        return matrix(responses)
    if set(responses) != set(weights):
        raise ValueError("Per-event response and weight inventories differ")
    weighted = [[Fraction(0), Fraction(0)] for _ in range(knots)]
    for key, w in weights.items():
        for i, (a, b) in enumerate(matrix(responses[key])):
            weighted[i][0] += w * a
            weighted[i][1] += w * b
    return weighted


def _coordinates(x, y, extrema, slack):
    lo, hi = extrema
    if (
        not all(
            isinstance(i, Integral)
            and not isinstance(i, (bool, np.bool_))
            and 0 <= i < len(y)
            for i in (lo, hi)
        )
        or not y[lo] == min(y) < 0 < max(y) == y[hi]
    ):
        raise ValueError("Expected the aligned negative and positive observed extrema")

    def det(u, v):
        return u[0] * v[1] - u[1] * v[0]

    base = det(x[lo], x[hi])
    if not base:
        raise ValueError("Extremum response rows are linearly dependent")
    # An ill-conditioned inversion can make roundoff in an integrated input
    # look like an additional response. Scale columns by their full-history
    # ranges, then require at least half binary64 precision in the two pivots.
    maxima = [max(abs(row[j]) for row in x) for j in (0, 1)]
    anchors = np.array(
        [[float(v / m) for v, m in zip(x[i], maxima, strict=True)] for i in (lo, hi)]
    )
    smallest = np.linalg.svd(anchors, compute_uv=False)[-1]
    if smallest <= np.sqrt(np.finfo(float).eps):
        raise ValueError("Extremum response rows are numerically ill-conditioned")
    coords = []
    for i, row in enumerate(x):
        left, right = det(row, x[hi]) / base, det(x[lo], row) / base
        if not left and not right:
            coords.append((i, Fraction(0), -abs(y[i])))
            continue
        if left <= 0 <= right:
            sign = 1  # Predicted contrast is bounded from below.
        elif right <= 0 <= left:
            sign = -1  # Negated predicted contrast is bounded from below.
        else:
            continue
        slope = sign * (left * y[lo] + right * y[hi]) * (1 - slack)
        coords.append((i, slope, sign * y[i]))
    return tuple(coords)


def prepare_screen(
    responses,
    observed,
    extrema,
    *,
    weights,
    fitting_event_count,
    fitting_scale,
    witness_sample_counts=None,
    exact_observations=False,
    affine_cancellation_verified=False,
    relative_margin_slack=FIT_MARGIN_SLACK,
) -> Screen:
    """Prepare bounds at one rate pair without reading any data or fitting a model.

    responses may be the weighted N-by-2 forward matrix or a mapping of event IDs
    to aligned N-by-2 matrices. In either case the caller supplies the corresponding
    weighted observed contrast, its two extremum indices (minimum, maximum), and
    verifies affine preparation/forcing cancellation. All post-cancellation
    forecasts must lie in the span of the two supplied columns with shared gains.
    If event lengths are omitted the aligned knots must be the complete scored
    trajectories of the witness events. No units or scientific names are assumed.
    """
    try:
        if exact_observations is not True or affine_cancellation_verified is not True:
            raise ValueError(
                "Require exact training observations and verified affine cancellation"
            )
        y = tuple(map(_number, observed))
        slack = _number(relative_margin_slack)
        if not 0 <= slack < 1:
            raise ValueError("Relative guided-amplitude slack must be in [0,1)")
        sizes = len(y) if witness_sample_counts is None else witness_sample_counts
        ws, den = _normalization(
            weights, fitting_event_count, fitting_scale, sizes, len(y)
        )
        x = _weighted_response(responses, ws, len(y))
        return Screen(den, _coordinates(x, y, extrema, slack))
    except INVALID as exc:
        return Screen(reason=str(exc))
