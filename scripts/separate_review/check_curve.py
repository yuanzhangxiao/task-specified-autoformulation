"""Read a served equation independently of the CasADi fit and fixed RK mesh.

An audit uses the public grammar's checked numerical tree for added functions,
physical latent levels, and adaptive DOP853 steps ending at command knots.
No solver or scoring decision consumes this result.
"""

from __future__ import annotations

from math import isfinite, tanh
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.function_arguments import terms
from scripts.graph_completion import traces, validate
from scripts.robust_transfer import backup


def system(names, point):
    """Recover the actual equation including the centered additive rate."""
    extra = point.get("addition")
    if extra is None:
        return validate.system(names, point)
    theta = point["result"]["theta"]
    if not isfinite(theta[-1]):
        raise ValueError("Invalid added gain")
    base = point | {"addition": None, "result": {"theta": theta[:-1]}}
    ys, us, init, rhs = validate.system(names, base)
    if set(extra) != {"axes", "term", "scale", "target"} or len(extra["axes"]) != 2:
        raise ValueError("Changed argument schema")
    if not 0 < extra["scale"] < float("inf"):
        raise ValueError("Invalid divisor")
    labels = [
        *(f"y{j + 1}" for j in range(len(ys))),
        *(f"z{j + 1}" for j in range(len(init))),
        *(f"u{j + 1}" for j in range(len(us))),
    ]
    pos = labels.index(extra["target"])
    if pos >= len(ys) + len(init):
        raise ValueError("Cannot change a supplied history")
    axes = []
    for arg in extra["axes"]:
        if (
            set(arg) != {"center", "name", "scale"}
            or not isfinite(arg["center"])
            or not 0 < arg["scale"] < float("inf")
        ):
            raise ValueError("Missing or invalid driver scaling")
        axes.append((labels.index(arg["name"]), arg["center"], arg["scale"]))
    op, template, settings = terms._term(extra["term"])
    shape, center = terms.checked(op, template, settings)
    gain = theta[-1] / extra["scale"]

    def modified(x, u):
        levels = (*x, *u)
        a, b = (tanh((levels[k] - m) / s) for k, m, s in axes)
        flow = float(shape.values(a, b, settings)) - center
        out = rhs(x, u)
        out[pos] += gain * flow
        return out

    return ys, us, init, modified


def reference(names, scales, label, point, schedule):
    if label == "persistence":
        return "persistence", {
            k: [v] * len(schedule["time"]) for k, v in schedule["initial"].items()
        }
    if label.startswith("invariant-") and point:
        return "filter", traces.filter_curve(names, point, schedule)
    if not point or "model" not in point:
        return "unavailable", None
    ys, us, start, fun = system(names, point)
    count = 0

    def limited(x, u):
        nonlocal count
        count += 1
        if count > 50_000:
            raise ArithmeticError("Adaptive integration budget exhausted")
        return fun(x, u)

    mode = "composite" if point.get("addition") else "ordinary"
    return mode, validate.replay((ys, us, start, limited), scales, schedule)


def served(route, prediction):
    label = prediction["served"]
    if prediction["selected"] != route["primary"]:
        raise ValueError("Unexpected service")
    if label == "persistence":
        return None
    if label == route["primary"]:
        item = route["selected"]
        if item is None or backup.name(item) != label:
            raise ValueError("Wrong primary")
        return item
    alternatives = [r["value"] for r in route["alternatives"] if r["id"] == label]
    if len(alternatives) != 1:
        raise ValueError("Unregistered substitute")
    return alternatives[0]


def check(folder: Path, method: str, env, route, prediction, schedule, *, verify=False):
    """One diagnostic per unique equation, scale, schedule and issued curve."""
    aliases, scales, variances = env
    point = served(route, prediction)
    label = prediction["served"]
    actual = prediction["curve"]["targets"]
    stamp = p.digest(
        [
            method,
            env,
            label,
            schedule,
            actual,
            backup.identity(point) if point and "model" in point else point,
        ]
    )
    path = folder / (stamp + ".json")
    if path.exists() or verify:
        row = p.load(path)
        if row["stamp"] != stamp:
            raise ValueError("Wrong verification record")
    else:
        row = {"stamp": stamp, "state": "unavailable", "max_sd": None, "rms_sd": None}
        try:
            state, trial = reference(aliases, scales, label, point, schedule)
            if trial is not None:
                row.update(validate.discrepancy(actual, trial, variances), state=state)
        except ArithmeticError:
            row["state"] = "integration_failed"
        p.save(path, row)
    return row | {"numerical_seal": p.digest(row)}
