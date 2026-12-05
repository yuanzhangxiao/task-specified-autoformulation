"""Training witnesses for scalar autonomous dynamics under held supplied inputs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import pairwise

from autoformalism.research.ordered_driver_certificate import _lower
from autoformalism.research.scalar_family_screen import _samples


def _holds(inputs: list[tuple[Fraction, ...]], n: int) -> Iterator[tuple[int, int]]:
    """Yield maximal constant-input intervals with at least three sampled times."""
    first = 0
    for i in range(1, n):
        if any(x[i] != x[i - 1] for x in inputs):
            if i - first >= 3:
                yield first, i - 1
            first = i
    if n - first >= 3:
        yield first, n - 1


def _number(q: Fraction) -> int | float:
    """Preserve exact recorded integers in readable witness values."""
    return q.numerator if q.denominator == 1 else float(q)


def _turn(
    y: tuple[Fraction, ...], t: tuple[Fraction, ...], first: int, last: int
) -> tuple[Fraction, dict]:
    """Find the largest earlier-to-later rise and fall in one left-to-right pass."""
    low = high = first
    up = down = Fraction(0)
    rise = fall = (first, first)
    for j in range(first + 1, last + 1):
        if y[j] - y[low] > up:
            up, rise = y[j] - y[low], (low, j)
        if y[high] - y[j] > down:
            down, fall = y[high] - y[j], (high, j)
        if y[j] < y[low]:
            low = j
        if y[j] > y[high]:
            high = j

    def pair(indices):
        return {
            "indices": list(indices),
            "times": [_number(t[i]) for i in indices],
            "values": [_number(y[i]) for i in indices],
        }

    bound = min(up, down) / 2
    return bound, {
        "interval_indices": [first, last],
        "interval_times": [_number(t[first]), _number(t[last])],
        "rise": pair(rise),
        "fall": pair(fall),
        "max_error_lower_bound": _lower(bound),
    }


def constant_input_turns(
    rows: Sequence[dict],
    target: str,
    *,
    supplied_names: Sequence[str],
    interpolation: str,
    exact_observations: bool | None,
    min_uniform_error: float = 0.0,
) -> dict:
    """Rank witnessed reversals for a measured scalar governed by y' = f(y,u).

    Under unique deterministic dynamics, a scalar, time-invariant, autonomous
    solution is monotone on any hold of all its inputs, for any initial value.
    Input-rate terms vanish inside such a hold under continuous piecewise-linear
    interpolation without jumps. The conclusion also covers instantaneous
    changes of coordinates such as y=z+a*u, which are offsets on a hold.
    An explicit clock, an additional dynamic state, or a general nonlinear
    readout of a hidden coordinate requires a separate family test.

    A nonincreasing forecast incurs uniform error at least half the largest
    recorded rise. A nondecreasing forecast incurs at least half the largest
    fall. Their minimum lower-bounds either orientation. Ranking uses exact
    stored sample values and deterministic event/index ties. The optional
    nomination threshold is in target units, distinct from NMSE/shape gates.
    A noise SD alone supplies no deterministic observation error envelope.
    """
    if (
        not rows
        or not isinstance(target, str)
        or not target
        or isinstance(supplied_names, (str, bytes))
        or not all(isinstance(n, str) and n for n in supplied_names)
        or len(set(supplied_names)) != len(supplied_names)
        or target in supplied_names
    ):
        raise ValueError("Expected training rows, target and complete supplied names")
    if exact_observations is not None and type(exact_observations) is not bool:
        raise ValueError("Expected a boolean or unknown observation contract")
    threshold = _samples([min_uniform_error])[0]
    if threshold < 0:
        raise ValueError("Expected a nonnegative nomination threshold")
    names = sorted(supplied_names)
    evidence = {
        "target": target,
        "supplied_names": names,
        "interpolation": interpolation,
        "exact_observations": exact_observations,
        "min_uniform_error": _number(threshold),
        "holds_examined": 0,
        "trigger": False,
        "max_error_lower_bound": None,
        "witnesses": [],
    }
    allowed = (
        interpolation == "continuous_piecewise_linear" and exact_observations is True
    )
    ranked: list[tuple[Fraction, str, int, dict]] = []
    seen = set()
    for row in rows:
        key = row["id"]
        if (
            not isinstance(key, str)
            or not key.startswith("train_")
            or len(key) <= len("train_")
            or key in seen
        ):
            raise ValueError("Expected distinct train_ event identifiers")
        seen.add(key)
        if set(row["supplied"]) != set(names):
            raise ValueError("Event must contain exactly the declared supplied inputs")
        t = _samples(row["time"])
        if len(t) < 2 or any(a >= b for a, b in pairwise(t)):
            raise ValueError("Expected at least two strictly increasing sample times")
        if target not in row["targets"]:
            raise ValueError("Missing observed target")
        y = _samples(row["targets"][target])
        inputs = [_samples(row["supplied"][s]) for s in names]
        if len(t) != len(y) or any(len(x) != len(t) for x in inputs):
            raise ValueError("Expected aligned input, target and time samples")
        if not allowed:
            continue
        for first, last in _holds(inputs, len(t)):
            evidence["holds_examined"] += 1
            bound, witness = _turn(y, t, first, last)
            if bound > 0:
                witness["event"] = key
                witness["input_values"] = {
                    s: _number(x[first]) for s, x in zip(names, inputs, strict=True)
                }
                # Downward rounding makes every displayed material bound auditable.
                witness["material"] = witness["max_error_lower_bound"] > threshold
                ranked.append((bound, key, first, witness))
    if not allowed:
        return evidence | {"status": "assumptions_unverified"}
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    witnesses = [item[3] for item in ranked]
    trigger = bool(witnesses and witnesses[0]["material"])
    return evidence | {
        "status": "material_turn" if trigger else "no_material_turn",
        "trigger": trigger,
        "max_error_lower_bound": witnesses[0]["max_error_lower_bound"]
        if ranked
        else 0.0,
        "witnesses": witnesses,
    }
