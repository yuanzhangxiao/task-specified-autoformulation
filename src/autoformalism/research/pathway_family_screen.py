"""Necessary sample relations for the executable public affine ODE family."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from fractions import Fraction
from itertools import combinations
from math import isfinite

import numpy as np

from autoformalism.research import construction_affine_family_consistency as affine
from autoformalism.research import freeze_candidates as freeze
from autoformalism.research import ordered_driver_certificate as order
from autoformalism.research.constant_input_turns import constant_input_turns
from autoformalism.research.memory_turn_capacity import one_lag_turn_capacity
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.research.scalar_family_screen import _samples

SCOPE = (
    "Shared coefficients, measured target initials, shared zero memory reset, "
    "and piecewise-linear interpolation of every supplied channel. Squares and "
    "products use those continuous interpolants. Bounds concern "
    "pointwise reproduction of the recorded training samples. A pooled NMSE bound, "
    "model identification and agreement with an unobserved true trajectory "
    "require separate evidence."
)


def _structure(candidate: dict, targets: list, supplied: list) -> dict | None:
    """Recognize the executable grammar, retaining every coefficient as free."""
    if (
        candidate.get("targets") != targets
        or candidate.get("supplied") != supplied
        or set(candidate.get("terms", {})) != set(targets)
        or "memory" not in candidate
    ):
        return None
    allowed = {
        "targets",
        "supplied",
        "terms",
        "memory",
        "id",
        "interval_score",
        "fitted",
        "optimizer_nfev",
        "pathway_routes",
        "revision",
    }
    if set(candidate) - allowed:
        return None
    memory = candidate["memory"]
    channels = set(targets + supplied)
    if memory is not None:
        if (
            not isinstance(memory, dict)
            or set(memory) != {"name", "driver", "receiver", "tau", "center"}
            or not isinstance(memory["name"], str)
            or not memory["name"]
            or memory["name"] in channels
            or memory["driver"] not in channels
            or memory["receiver"] not in targets
            or not isfinite(memory["tau"])
            or memory["tau"] <= 0
            or not isfinite(memory["center"])
        ):
            return None
        channels.add(memory["name"])
    terms = {}
    arities = {
        "constant": 0,
        "level": 1,
        "contrast": 2,
        "increment": 1,
        "square": 1,
        "product": 2,
    }
    for y, equation in candidate["terms"].items():
        terms[y] = []
        for item in equation:
            kind, args = item.get("kind"), item.get("channels")
            if (
                set(item) - {"kind", "channels", "coefficient"}
                or kind not in arities
                or not isinstance(args, (list, tuple))
                or len(args) != arities[kind]
                or not set(args) <= channels
                or (
                    kind in {"increment", "square", "product"}
                    and not set(args) <= set(supplied)
                )
            ):
                return None
            terms[y].append({"kind": kind, "channels": list(args)})
    return freeze.describe(candidate | {"terms": terms})


def _forcing_constraints(
    rows: list[dict], inputs: list[str], products: list[tuple[str, str]]
) -> Iterator[tuple[Fraction, ...]]:
    """Cancel linear inputs at knots and quadratic forcings also at midpoints."""
    knots = {}
    for name in inputs:
        traces = [_samples(r["supplied"][name]) for r in rows]
        knots[name] = list(zip(*traces, strict=True))
        yield from dict.fromkeys(knots[name])
    for a, b in products:
        # A quadratic vanishing at three distinct points is zero throughout
        # the interval. Endpoint checks alone miss a product of crossing ramps.
        previous = None
        for x, y in zip(knots[a], knots[b], strict=True):
            yield tuple(left * right for left, right in zip(x, y, strict=True))
            if previous is not None:
                previous_x, previous_y = previous
                yield tuple(
                    (l0 + l1) * (r0 + r1) / 4
                    for l0, l1, r0, r1 in zip(previous_x, x, previous_y, y, strict=True)
                )
            previous = (x, y)


def _superposition(
    rows: list[dict],
    target: str,
    initials: list[str],
    inputs: list[str],
    products: list[tuple[str, str]],
    delta: float,
) -> dict | None:
    """Bound error using null vectors of exact initial and complete-knot constraints.

    With sum(w)=0, weighted affine drift and the common hidden reset cancel.
    Cancel every upstream observed initial, supplied history and continuous
    product forcing. The weighted state then solves a homogeneous ODE from
    zero. The coordinate shift H*u and its initial correction cancel for any H.
    """
    n = len(rows)
    if n < 2:
        return None
    if n > affine.MAX_TRAJECTORIES:
        raise affine._Unsupported("too many events in a common-grid group")
    conditions = [[Fraction(1)] * n]
    for name in initials:
        conditions.append([_samples([r["targets"][name][0]])[0] for r in rows])
    basis = affine._null_vectors(conditions, n)
    if not basis:
        return None
    for values in _forcing_constraints(rows, inputs, products):
        if any(sum(w * v for w, v in zip(b, values, strict=True)) for b in basis):
            conditions.append(list(values))
            basis = affine._null_vectors(conditions, n)
            if not basis:
                return None
    observed = [_samples(r["targets"][target]) for r in rows]
    best, witness = Fraction(delta), None
    for weights in basis:
        active = [(j, w) for j, w in enumerate(weights) if w]
        norm = sum(abs(w) for _, w in active)
        for i, t in enumerate(rows[0]["time"]):
            residual = sum(w * observed[j][i] for j, w in active)
            bound = abs(residual) / norm
            if bound <= best:
                continue
            best = bound
            witness = {
                "kind": "quadratic_forcing_superposition"
                if products
                else "affine_superposition",
                "target": target,
                "events": [rows[j]["id"] for j, _ in active],
                "weights": {rows[j]["id"]: str(w) for j, w in active},
                "index": i,
                "time": float(t),
                "observed_values": [str(observed[j][i]) for j, _ in active],
                "weighted_residual": str(residual),
                "exact_error_lower_bound": str(bound),
                "max_error_lower_bound": order._lower(bound),
                "pointwise_tolerance": delta,
                "upstream_target_initials": initials,
                "upstream_supplied_histories": inputs,
                "quadratic_forcings_checked_at_knots_and_midpoints": [
                    list(p) for p in products
                ],
            }
    return witness


def _ordered(
    rows: list[dict], target: str, inputs: list[str], drivers: list[str], delta: float
) -> list[dict]:
    """Reuse the signed-driver certificate only for scalar closed equations."""
    bounds: dict[str, dict] = {k: {} for k in drivers}
    events = [
        {
            "id": r["id"],
            "time": tuple(map(float, r["time"])),
            "y": _samples(r["targets"][target]),
            "inputs": {k: np.array(_samples(r["supplied"][k])) for k in inputs},
        }
        for r in rows
    ]
    for a, b in combinations(events, 2):
        if a["time"] != b["time"] or a["y"][0] != b["y"][0]:
            continue
        equal = {k: a["inputs"][k] == b["inputs"][k] for k in inputs}
        for driver, best in bounds.items():
            same = np.ones(len(a["time"]), dtype=bool)
            for other in inputs:
                if other != driver:
                    same &= equal[other]
            for high, low in ((a, b), (b, a)):
                order._ordered_pair(
                    high, low, driver, same, "linear_complete_knots", best
                )
    result = []
    for driver, best in bounds.items():
        if len(best) < 2:
            continue
        bound = min(record[0] for record in best.values()) / 2
        if bound > Fraction(delta):
            pairs = {k: order._witness(v, driver, inputs) for k, v in best.items()}
            result.append(
                {
                    "kind": "opposing_driver_order",
                    "target": target,
                    "driver": driver,
                    "events": sorted(
                        {
                            p[s]
                            for p in pairs.values()
                            for s in ("high_event", "low_event")
                        }
                    ),
                    "sign_witnesses": pairs,
                    "exact_error_lower_bound": str(bound),
                    "max_error_lower_bound": order._lower(bound),
                    "pointwise_tolerance": delta,
                }
            )
    return result


def _hold(
    rows: list[dict], target: str, inputs: list[str], memory: dict | None, delta: float
) -> dict | None:
    """Check scalar or triangular one-lag turn capacity on true input holds."""
    subset = [r | {"supplied": {k: r["supplied"][k] for k in inputs}} for r in rows]
    check = constant_input_turns if memory is None else one_lag_turn_capacity
    result = check(
        subset,
        target,
        supplied_names=inputs,
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=delta,
    )
    choices = [w for w in result["witnesses"] if w["material"]]
    if memory:
        paired = result["drivers"][memory["driver"]]["proof"]
        if paired:
            choices.append(paired)
    if not choices:
        return None
    best = max(choices, key=lambda w: w["max_error_lower_bound"])
    return {
        "kind": "one_lag_hold_turns" if memory else "scalar_hold_turns",
        "target": target,
        "events": [best["event"]],
        "hold": best,
        "max_error_lower_bound": best["max_error_lower_bound"],
        "pointwise_tolerance": delta,
        "upstream_supplied_histories": inputs,
    }


def family_screen(
    candidate: dict, rows: list[dict], scales: dict, tolerance_fraction: float
) -> dict:
    """Seek parameter-independent conflicts at a registered per-target tolerance.

    Supply the actual piecewise-linear forecast channels, including transformed
    knot values for models that interpolate those features. Every target history
    after its initial value enters only as an observation to be tested.
    """
    targets, supplied = freeze._inventory(rows)
    if (
        set(scales) != set(targets)
        or any(not isfinite(v) or v <= 0 for v in scales.values())
        or not isfinite(tolerance_fraction)
        or tolerance_fraction < 0
        or any(not isfinite(tolerance_fraction * v) for v in scales.values())
    ):
        raise ValueError(
            "Expected finite positive target scales and nonnegative tolerance"
        )
    report = {
        "status": "inconclusive",
        "excluded": False,
        "witnesses": [],
        "checks": {},
        "unresolved": [],
        "scope": SCOPE,
    }
    desc = _structure(candidate, targets, supplied)
    if desc is None:
        report["unresolved"].append(
            "Unsupported equation grammar or initialization policy"
        )
        return report
    groups = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        groups[tuple(row["time"])].append(row)
    for target in targets:
        delta = float(tolerance_fraction * scales[target])
        states, supplied_ancestors = _ancestors(target, desc["rhs_sources"])
        inputs = sorted(supplied_ancestors)
        initials = sorted(states & set(targets))
        hidden = states - set(targets)
        memory = candidate["memory"] if hidden else None
        products = sorted(
            {
                tuple(sorted((p["channels"][0], p["channels"][-1])))
                for s in initials
                for p in candidate["terms"][s]
                if p["kind"] in {"square", "product"}
            }
        )
        checks = report["checks"][target] = [
            "quadratic_forcing_superposition" if products else "affine_superposition"
        ]
        for group in groups.values():
            try:
                proof = _superposition(group, target, initials, inputs, products, delta)
            except affine._Unsupported as exc:
                report["unresolved"].append(f"{target} superposition: {exc}")
                continue
            if proof:
                report["witnesses"].append(proof)
        if initials != [target] or (memory and memory["driver"] not in inputs):
            continue
        checks.append("one_lag_hold_turns" if memory else "scalar_hold_turns")
        proof = _hold(rows, target, inputs, memory, delta)
        if proof:
            report["witnesses"].append(proof)
        if memory is None:
            increments = {
                p["channels"][0]
                for p in candidate["terms"][target]
                if p["kind"] == "increment"
            }
            drivers = sorted(
                set(inputs) - increments - {name for pair in products for name in pair}
            )
            if drivers:
                checks.append("opposing_driver_order")
                report["witnesses"].extend(
                    _ordered(rows, target, inputs, drivers, delta)
                )
    if report["witnesses"]:
        report.update(status="conflict", excluded=True)
    return report
