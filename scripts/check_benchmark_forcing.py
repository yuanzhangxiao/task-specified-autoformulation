"""Analytic input convention check for external benchmark readers and solvers.

This is a public verification problem. It needs only standard Python. A reader
should load the request using the same code path that will serve experiments,
solve the specified scalar ODE, and return one value at every knot.
"""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path
from sys import float_info

TIMES = (0.0, 0.125, 0.3, 1.25, 1.5, 2.0, 2.125, 2.875, 4.0)
INPUT = (0.0, 0.0, 1.0, 1.0, 0.0, 0.0, -0.75, 0.5, 0.0)
START, TAU = 0.25, 0.7
MODES = ("linear", "held")
ATOL = 1e-7


def request(mode: str) -> dict:
    """Return the public problem without the solution."""
    if mode not in MODES:
        raise ValueError("Unknown input convention")
    return {
        "id": "input-convention-1",
        "time_seconds": list(TIMES),
        "u_volts": list(INPUT),
        "interpolation": mode,
        "between_knots": (
            "linear between adjacent samples"
            if mode == "linear"
            else "left sample on [t_i, t_{i+1})"
        ),
        "equation": "dy/dt = (u - y)/tau",
        "tau_seconds": TAU,
        "y0_volts": START,
        "return": "y in volts at all time knots including the initial value",
    }


def reference(mode: str) -> list[float]:
    """Convolve each constant or affine interval with an exponential kernel."""
    request(mode)
    y = [START]
    for i, (a, b) in enumerate(pairwise(TIMES)):
        h = b - a
        weight = -math.expm1(-h / TAU)
        slope = (INPUT[i + 1] - INPUT[i]) / h if mode == "linear" else 0.0
        value = y[-1] + weight * (INPUT[i] - y[-1])
        y.append(value + slope * (h - TAU * weight))
    return y


def check(mode: str, predictions: dict) -> dict:
    """Diagnose a convention swap without accepting the alternate convention."""
    if type(predictions) is not dict or predictions.keys() != {"y"}:
        raise ValueError("Expected a JSON object with only a y field")
    values = predictions["y"]
    if (
        type(values) is not list
        or len(values) != len(TIMES)
        or any(
            type(v) not in (float, int) or not abs(v) <= float_info.max for v in values
        )
    ):
        raise ValueError(f"Expected {len(TIMES)} finite numbers including y(0)")

    def errors(convention: str) -> list[float]:
        return [
            abs(actual - expected)
            for actual, expected in zip(values, reference(convention), strict=True)
        ]

    diff = errors(mode)
    worst = max(diff)
    other = "held" if mode == "linear" else "linear"
    return {
        "expected": mode,
        "passes": worst <= ATOL,
        "max_abs_error_volts": worst,
        "worst_time_seconds": TIMES[diff.index(worst)],
        "tolerance_volts": ATOL,
        "matches_other_convention": other if max(errors(other)) <= ATOL else None,
    }


def _single(pairs: list) -> dict:
    if len(pairs) != 1:
        raise ValueError("Expected exactly one y field")
    return dict(pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convention", choices=MODES, required=True)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--reference", action="store_true")
    flags.add_argument("--check", type=Path, metavar="PREDICTIONS.json")
    args = parser.parse_args()
    mode = args.convention
    if args.check is not None:
        try:
            with args.check.open(encoding="utf8") as stream:
                raw = stream.read(4097)
            if len(raw) > 4096:
                raise ValueError("Prediction file too large for nine numbers")
            result = check(
                mode, json.loads(raw, object_pairs_hook=_single, parse_int=float)
            )
        except (ValueError, OSError, RecursionError) as exc:
            parser.error(str(exc))
    else:
        result = {"y": reference(mode)} if args.reference else request(mode)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("passes", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
