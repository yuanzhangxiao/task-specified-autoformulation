"""Independent post-lock DOP853 replay for small public flow graphs.

No solver, proposal or selector imports. Coefficients come directly from the
locked equation. This is a check of integration only, never an alternative
forecast, fit or source of votes. Composite expressions fail closed.
"""

from __future__ import annotations

from math import asinh, isfinite, sin, tanh
from statistics import median

import numpy as np
from scipy.integrate import solve_ivp


def units(rows):
    """Reconstruct the public scale and physical time corresponding to one unit."""
    names = (
        rows[0]["inputs"]
        | rows[0]["auxiliaries"]
        | rows[0]["targets"]
        | rows[0]["covariates"]
    )
    maxima = dict.fromkeys(names, 0.0)
    for row in rows:
        traces = row["inputs"] | row["auxiliaries"] | row["targets"]
        if traces.keys() | row["covariates"].keys() != names.keys():
            raise ValueError("Changed channel roster")
        for k, values in (
            traces | {n: [v] for n, v in row["covariates"].items()}
        ).items():
            maxima[k] = max(maxima[k], max(map(abs, values)))
    return {k: (v or 1.0) for k, v in maxima.items()}, median(
        r["time"][-1] - r["time"][0] for r in rows
    ) / 60


def factor(k, x, w):
    if k == "level":
        return x
    if k == "sat":
        return x / (w + abs(x))
    if k == "hill":
        return x * x / (x * x + w * w)
    if k == "inhibit":
        return w * w / (x * x + w * w)
    return {"log": asinh, "tanh": tanh, "sin": sin}[k](x / w)


def system(aliases, point):
    if "model" not in point or point.get("addition"):
        raise ValueError("Standalone flow equations only")
    model = point["model"]
    rates = model["flows"]
    theta = point["result"]["theta"]
    targets = sorted(
        (k for k in aliases if k.startswith("y")), key=lambda x: int(x[1:])
    )
    sources = sorted(
        (k for k in aliases if k.startswith("u")), key=lambda x: int(x[1:])
    )
    hidden = model["hidden"]
    order = [*targets, *(f"z{i + 1}" for i in range(len(hidden))), *sources]
    count = len(hidden) + len(targets)
    cursor = len(rates)
    terms = []
    for j, flow in enumerate(rates):
        effect = [
            (order.index(label[1:]), 1 if label[0] == "+" else -1)
            for label in flow["effects"]
        ]
        if any(i >= count for i, _ in effect):
            raise ValueError("Effect on a supplied signal")
        args = [order.index(k) for k in flow["factors"]]
        name = flow["shape"]
        w = 1.0
        if name != "level":
            w = theta[cursor]
            cursor += 1
        terms.append((theta[j], effect, args, name, w))
    start = []
    for kind in hidden:
        start.append(0.0 if kind == "zero" else theta[cursor])
        cursor += int(kind != "zero")
    if cursor != len(theta) or not all(map(isfinite, theta)):
        raise ValueError("Different coefficients or hidden initial conditions")

    def rhs(x, u):
        values = [*x, *u]
        out = [0.0] * count
        for gain, eff, args, name, w in terms:
            term = gain
            if args:
                term *= factor(name, values[args[0]], w)
                for q in args[1:]:
                    term *= values[q]
            for i, s in eff:
                out[i] += s * term
        return out

    return [aliases[k] for k in targets], [aliases[k] for k in sources], start, rhs


def replay(equations, scales, q):
    """Restart the adaptive solver at each change of command slope."""
    ys, us, start, fun = equations
    scale, duration = scales
    if set(q) != {"time", "initial", "inputs", "auxiliaries", "covariates"} or q[
        "initial"
    ].keys() != set(ys):
        raise ValueError("Expected input-only schedule")
    time = np.asarray(q["time"], float)
    signals = (
        q["inputs"]
        | q["auxiliaries"]
        | {k: [v] * len(time) for k, v in q["covariates"].items()}
    )
    if set(signals) != set(us) or not all(np.diff(time) > 0) or len(time) < 2:
        raise ValueError("Clock or channels differ")
    states = [[*(q["initial"][k] / scale[k] for k in ys), *start]]
    u = np.asarray([[v / scale[k] for v in signals[k]] for k in us]).T
    for i, dt in enumerate(np.diff(time) / duration):
        left = u[i]
        slope = (u[i + 1] - left) / dt

        def rhs(s, x, a=left, b=slope):
            return fun(x, a + s * b)

        result = solve_ivp(
            rhs, (0.0, dt), states[-1], method="DOP853", rtol=2e-11, atol=2e-13
        )
        if not result.success or not np.isfinite(result.y).all():
            raise ArithmeticError("Independent equation replay incomplete")
        states.append(result.y[:, -1].tolist())
    return {
        k: np.array([q["initial"][k], *(row[j] * scale[k] for row in states[1:])])
        for j, k in enumerate(ys)
    }


def discrepancy(forecast, other, variances):
    if other.keys() != forecast.keys() or other.keys() != variances.keys():
        raise ValueError("Incomplete trace")
    errors = []
    for key, x in forecast.items():
        y = other[key]
        if (
            len(x) != len(y)
            or x[0] != y[0]
            or not (np.isfinite(x).all() and np.isfinite(y).all())
        ):
            raise ValueError("Initial, finite value or length mismatch")
        errors.append(np.abs(y[1:] - np.array(x[1:])) / np.sqrt(variances[key]))
    return {
        "max_sd": float(np.max(errors)),
        "rms_sd": float(np.mean(np.square(errors)) ** 0.5),
    }
