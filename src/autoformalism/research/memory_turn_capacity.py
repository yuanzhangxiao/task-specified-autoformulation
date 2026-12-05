"""Training-only bounds on the turns of an affine scalar equation with one real lag."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction

from autoformalism.research.constant_input_turns import constant_input_turns
from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.scalar_family_screen import _samples


def _prefix_drops(y: Sequence[Fraction]) -> list[Fraction]:
    """Largest earlier-to-later drop in each prefix, including a zero-step drop."""
    high, drop = y[0], Fraction(0)
    result = []
    for v in y:
        high = max(high, v)
        drop = max(drop, high - v)
        result.append(drop)
    return result


def _one_turn_bound(y: Sequence[Fraction]) -> tuple[Fraction, dict]:
    """Exact sampled uniform distance to the union of peak and valley sequences."""
    fits = []
    for direction, values in (("peak", y), ("valley", [-v for v in y])):
        prefix = _prefix_drops(values)
        suffix = list(reversed(_prefix_drops(values[::-1])))
        # A peak is nondecreasing up to k and nonincreasing after k. The
        # two half-errors can be attained together by raising the shared apex.
        worst, split = min(
            (max(left, right), k)
            for k, (left, right) in enumerate(zip(prefix, suffix, strict=True))
        )
        fits.append((worst / 2, direction, split))
    bound, direction, split = min(fits)
    return bound, {
        "best_orientation": direction,
        "best_split_offset": split,
        "orientation_lower_bounds": {d: _lower(e) for e, d, _ in fits},
        "max_error_lower_bound": _lower(bound),
    }


def _orientation(witness: dict) -> str | None:
    """Two disjoint signed intervals force either a peak or a valley between them."""
    a, b = witness["rise"]["indices"]
    c, d = witness["fall"]["indices"]
    if b <= c:
        return "peak"
    if d <= a:
        return "valley"
    return None


def _driver_conflict(
    rows: dict[str, dict], material: dict[str, list[dict]], driver: str
) -> dict | None:
    """Find opposing required turns while the lag's own input remains fixed."""
    strongest = None
    for event, holds in sorted(material.items()):
        row = rows[event]
        u = _samples(row["supplied"][driver])
        segment = 0
        starts = []
        for i, v in enumerate(u):
            if i and v != u[i - 1]:
                segment = i
            starts.append(segment)
        orientations = defaultdict(dict)
        for w in sorted(holds, key=lambda w: w["interval_indices"][0]):
            direction = _orientation(w)
            if direction is None:
                continue
            lo, hi = w["interval_indices"]
            # Every recorded all-input hold lies inside one single-driver hold.
            if starts[lo] != starts[hi]:
                raise ValueError("Turn witness crosses a change in its lag driver")
            per_segment = orientations[starts[lo]]
            old = per_segment.get(direction)
            if old is None or w["max_error_lower_bound"] > old["max_error_lower_bound"]:
                per_segment[direction] = w
        for pair in orientations.values():
            if len(pair) != 2:
                continue
            peak, valley = pair["peak"], pair["valley"]
            bound = min(peak["max_error_lower_bound"], valley["max_error_lower_bound"])
            if strongest is not None and strongest["max_error_lower_bound"] >= bound:
                continue
            lo = min(w["interval_indices"][0] for w in pair.values())
            hi = max(w["interval_indices"][1] for w in pair.values())
            strongest = {
                "event": event,
                "driver": driver,
                "driver_value": row["supplied"][driver][lo],
                "constant_indices": [lo, hi],
                "constant_times": [row["time"][lo], row["time"][hi]],
                "peak": peak,
                "valley": valley,
                "max_error_lower_bound": bound,
            }
    return strongest


def one_lag_turn_capacity(
    rows: Sequence[dict],
    target: str,
    *,
    supplied_names: Sequence[str],
    interpolation: str,
    exact_observations: bool | None,
    min_uniform_error: float = 0.0,
) -> dict:
    """Assess affine y'=a*y+b(u)+z with z'=g*(u_driver-center)-decay*z.

    Input increment terms in the parent vanish inside each complete continuous
    hold. Write w=y' within a hold. Then (exp(-a*t)*w)'=exp(-a*t)*z'(t),
    whose sign is constant. Thus the solution has at most one turn there, for
    every finite real a, positive decay (including decay=-a), and initial values.
    Projecting measured samples onto the larger set of one-turn sequences gives
    a lower bound for this differential family, independent of all coefficients.

    If the registered signed pairs on one hold force a peak, the lag derivative
    must be negative on that hold. A required valley similarly implies positive
    lag derivative. When this lag's input stays constant through both holds in a
    single event, z' has one sign throughout, even if other inputs change during
    the intervening time. A zero lag derivative cannot produce either turn.
    This second certificate excludes jointly reproducing those registered pairs.
    A within-hold bound on the full trace alone need not exclude the two pairs.

    Inputs and observation contract follow constant_input_turns. All bounds
    concern maximum absolute error at the observed knots, in target units.
    """
    evidence = constant_input_turns(
        rows,
        target,
        supplied_names=supplied_names,
        interpolation=interpolation,
        exact_observations=exact_observations,
        min_uniform_error=min_uniform_error,
    )
    available = evidence["status"] != "assumptions_unverified"
    result = {
        "status": "assessed" if available else "assumptions_unverified",
        "target": target,
        "supplied_names": evidence["supplied_names"],
        "holds_examined": evidence["holds_examined"],
        "min_uniform_error": evidence["min_uniform_error"],
        "material_holds": 0,
        "max_error_lower_bound": None,
        "witnesses": [],
        "drivers": {},
    }
    by_id = {r["id"]: r for r in rows}
    material = defaultdict(list)
    for scalar_w in evidence["witnesses"]:
        event = scalar_w["event"]
        if scalar_w["material"]:
            material[event].append(scalar_w)
        lo, hi = scalar_w["interval_indices"]
        values = _samples(by_id[event]["targets"][target][lo : hi + 1])
        bound, scores = _one_turn_bound(values)
        if bound:
            w = {
                "event": event,
                "interval_indices": [lo, hi],
                "interval_times": scalar_w["interval_times"],
                "best_split_index": lo + scores.pop("best_split_offset"),
                "material": scores["max_error_lower_bound"] > min_uniform_error,
                **scores,
            }
            result["witnesses"].append(w)
    result["witnesses"].sort(
        key=lambda w: (-w["max_error_lower_bound"], w["event"], w["interval_indices"])
    )
    if available:
        result["material_holds"] = sum(w["material"] for w in result["witnesses"])
        result["max_error_lower_bound"] = max(
            (w["max_error_lower_bound"] for w in result["witnesses"]), default=0.0
        )
    for name in evidence["supplied_names"]:
        proof = _driver_conflict(by_id, material, name)
        result["drivers"][name] = {
            "strict_turns_impossible": bool(proof) if available else None,
            "status": "opposite_turns_on_constant_driver"
            if proof
            else ("no_certificate" if available else "assumptions_unverified"),
            "uniform_error_lower_bound": max(
                result["max_error_lower_bound"],
                proof["max_error_lower_bound"] if proof else 0.0,
            )
            if available
            else None,
            "proof": proof,
        }
    return result
