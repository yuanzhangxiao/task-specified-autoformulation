"""Turn a measured fitting-event reversal into signed forecast inequalities."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite

import numpy as np

from autoformalism.research.constant_input_turns import constant_input_turns
from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.scalar_family_screen import _samples


def turn_constraints(fitting: Sequence[dict], target: str, trigger: dict) -> list[dict]:
    """Derive margins from the existing nomination threshold in target units.

    If both forecast endpoint errors are at most epsilon in magnitude, the
    signed forecast change is at least abs(observed change) - 2*epsilon.
    A material hold has a strictly positive margin for both its rise and fall.

    Recompute the nomination using the supplied fitting events. A stale event
    index, omitted material hold or receipt from another panel must not change
    the registered constraints. The same pair always denotes one inequality.
    """
    epsilon = trigger["min_uniform_error"]
    generated = constant_input_turns(
        fitting,
        target,
        supplied_names=trigger["supplied_names"],
        interpolation=trigger["interpolation"],
        exact_observations=trigger["exact_observations"],
        min_uniform_error=epsilon,
    )
    if generated != trigger:
        raise ValueError("Turn receipt disagrees with the supplied fitting events")
    if not generated["trigger"]:
        return []
    tolerance = _samples([epsilon])[0]
    constraints = {}
    for witness in generated["witnesses"]:
        if not witness["material"]:
            continue
        event = witness["event"]
        for kind, sign in (("rise", 1), ("fall", -1)):
            pair = witness[kind]
            first, last = pair["indices"]
            a, b = _samples(pair["values"])
            change = b - a
            # Round the required minimum downward to retain necessity.
            margin = _lower(sign * change - 2 * tolerance)
            if not isfinite(float(change)) or margin <= 0:
                raise ValueError("Material turn requires finite representable changes")
            constraints[event, first, last] = {
                "event": event,
                "first": first,
                "last": last,
                "sign": sign,
                "observed_values": pair["values"],
                "observed_change": float(change),
                "minimum_change": margin,
                "max_endpoint_error": epsilon,
            }
    return [constraints[k] for k in sorted(constraints)]


def audit_turns(constraints: Sequence[dict], predictions: Mapping) -> dict:
    """Audit original forecast curves independently of the solver's design matrix.

    Accept margin equality within at most 64 binary64 epsilons at the endpoint
    scale and 1e-8 of the positive required change. Strict direction must also
    exceed the endpoint roundoff. Record the actual endpoint errors separately:
    a common offset can preserve all inequalities while missing the levels.
    Empty constraints produce an explicit inapplicable verdict.
    """
    rows = []
    roundoff_factor = 64 * np.finfo(float).eps
    for c in constraints:
        event, first, last = c["event"], c["first"], c["last"]
        sign = c["sign"]
        if (
            not isinstance(event, str)
            or not event.startswith("train_")
            or event not in predictions
            or type(first) is not int
            or type(last) is not int
            or not 0 <= first < last
            or type(sign) is not int
            or sign not in (1, -1)
        ):
            raise ValueError("Require an ordered fitting-event pair and signed change")
        values = np.asarray(predictions[event], dtype=float)
        if values.ndim != 1 or last >= len(values):
            raise ValueError("Incomplete forecast for a registered fitting-event pair")
        a, b = float(values[first]), float(values[last])
        low, high = c["observed_values"]
        minimum, epsilon = c["minimum_change"], c["max_endpoint_error"]
        if (
            not all(isfinite(v) for v in (a, b, low, high, minimum, epsilon))
            or minimum <= 0
            or epsilon < 0
        ):
            raise ValueError("Expected finite endpoints and positive required change")
        change = b - a
        slack = sign * change - minimum
        max_error = max(abs(a - low), abs(b - high))
        if not all(isfinite(v) for v in (change, slack, max_error)):
            raise ValueError("Overflow in turn audit")
        roundoff = roundoff_factor * max(abs(a), abs(b), abs(low), abs(high), minimum)
        numerical_tolerance = min(roundoff, 1e-8 * minimum)
        direction = sign * change > roundoff
        rows.append(
            {
                **c,
                "forecast_values": [a, b],
                "forecast_change": change,
                "margin_slack": slack,
                "margin_tolerance": float(numerical_tolerance),
                "direction_passed": bool(direction),
                "passed": bool(direction and slack >= -numerical_tolerance),
                "endpoint_error": max_error,
                "endpoint_envelope_passed": bool(max_error <= epsilon + roundoff),
            }
        )
    return {
        "applicable": bool(rows),
        "passed": bool(rows) and all(r["passed"] for r in rows),
        "direction_passed": bool(rows) and all(r["direction_passed"] for r in rows),
        "endpoint_envelope_passed": bool(rows)
        and all(r["endpoint_envelope_passed"] for r in rows),
        "maximum_shortfall": max([0.0, *(-r["margin_slack"] for r in rows)])
        if rows
        else None,
        "rows": rows,
    }
