"""Optional offline equation check. Requires NumPy, CasADi and the trusted verify.py.

Integrate the portable fitted equations independently from the project. Check all
training errors. On the review panel, differentiate the *discrete* step with
respect to a sustained increase in each supplied input. Compare these derivatives
with the archived solution of the continuous sensitivity equations.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
from pathlib import Path

import casadi as ca
import numpy as np

if __package__:
    from .verify import unpack, validate
else:
    from verify import unpack, validate


OPS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
    "neg": operator.neg,
    "exp": ca.exp,
    "log": ca.log,
    "sq": lambda a: a**2,
    "sin": ca.sin,
    "lt": operator.lt,
    "le": operator.le,
    "not": ca.logic_not,
    "fabs": ca.fabs,
    "if_else_zero": lambda a, b: ca.if_else(a, b, 0),
    "inv": lambda a: 1 / a,
    "tanh": ca.tanh,
    "asinh": ca.asinh,
    "log1p": ca.log1p,
}
OP_CODE = {getattr(ca, "OP_" + k.upper()): k for k in OPS}
BINARY = {"add", "sub", "mul", "div", "lt", "le", "if_else_zero"}


def bind(record, x, u):
    """Restore a small acyclic arithmetic table. Reject unknown operations."""
    table = []

    def checked(j, size):
        validate(type(j) is int and 0 <= j < size, "Invalid node index")
        return j

    terms = record["terms"]
    validate(type(terms) is list and 0 < len(terms) <= 4096, "Invalid table size")
    for row in terms:
        validate(
            type(row) is list and len(row) in (2, 3) and type(row[0]) is str, "Bad term"
        )
        name, *inputs = row
        validate(len(inputs) == 1 + int(name in BINARY), "Wrong arity")
        if name == "number":
            v = inputs[0]
            validate(
                type(v) in (int, float) and math.isfinite(v), "Nonfinite coefficient"
            )
            item = ca.SX(v)
        elif name in ("state", "port"):
            symbols = x if name == "state" else u
            item = symbols[checked(inputs[0], symbols.numel())]
        else:
            validate(name in OPS, "Unexpected operation")
            args = [table[checked(j, len(table))] for j in inputs]
            item = OPS[name](*args)
        table.append(item)

    def read(indices):
        validate(type(indices) is list and 1 <= len(indices) <= 64, "Bad coordinates")
        return ca.vertcat(*(table[checked(i, len(table))] for i in indices))

    rhs = read(record["rates"])
    validate(rhs.numel() == x.numel(), "Missing derivative")
    return rhs, read(record["outputs"])


def step(record: dict, nu: int, steps: int, derivatives: bool) -> ca.Function:
    """Advance one data interval. Differentiate the completed map if requested."""
    n = len(record["rates"])
    m = nu + len(record["prepared"])
    validate(
        1 <= nu <= m <= 64 and type(steps) is int and 1 <= steps <= 256,
        "Grid or port count",
    )
    x = ca.SX.sym("state", n)
    port = ca.SX.sym("port", m)
    f, h = bind(record, x, port)
    rhs = ca.Function("rhs", [x, port], [f])
    read = ca.Function("output", [x, port], [h])
    dt = ca.SX.sym("interval")
    a, b = ca.SX.sym("left", m), ca.SX.sym("right", m)
    du = ca.SX.sym("displacement", nu)
    left = a + ca.vertcat(du, ca.SX.zeros(m - nu))
    z = x
    size = dt / steps
    for j in range(steps):
        v = left + (b - a) * (j / steps)
        w = left + (b - a) * ((j + 0.5) / steps)
        end = left + (b - a) * ((j + 1) / steps)
        k1 = rhs(z, v)
        k2 = rhs(z + size * 0.5 * k1, w)
        k3 = rhs(z + size * 0.5 * k2, w)
        k4 = rhs(z + size * k3, end)
        z = z + size / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    y = read(z, end)
    vec, observed = x, y
    if derivatives:
        p = ca.SX.sym("sensitivity", n, nu)

        def diff(eq):
            return ca.vec(ca.jacobian(eq, x) @ p + ca.jacobian(eq, du))

        vec = ca.vertcat(x, ca.vec(p))
        observed = diff(y)
        z = ca.vertcat(z, diff(z))
    start = ca.SX.sym("start", vec.numel())
    reset = ca.SX.sym("reset")
    z, observed = ca.substitute(
        [z, observed], [du, vec], [ca.SX.zeros(nu), ca.if_else(reset, start, vec)]
    )
    return ca.Function("interval", [vec, start, reset, dt, a, b], [z, observed])


def schedule(case: dict, events: list):
    """Extract only input schedules and grids for constructing the forcing."""
    units = case["units"]
    inputs = [case["names"][k] for k in case["u"]]
    sizes = np.array([len(e["time"]) - 1 for e in events])
    validate(len(sizes) > 0 and min(sizes) > 0, "Missing schedule")
    delta = np.concatenate([np.diff(e["time"]) / units["duration"] for e in events])
    validate(np.isfinite(delta).all() and min(delta) > 0, "Bad schedule spacing")

    def gather(section):
        return np.stack(
            [
                np.concatenate(
                    [
                        np.array(e["inputs"][u][section]) / units["scale"][u]
                        for e in events
                    ]
                )
                for u in inputs
            ]
        )

    return sizes, delta, gather(slice(None, -1)), gather(slice(1, None))


def integrate(record: dict, grid, steps: int, derivatives: bool = False):
    """Roll out every event from its fixed preparation with no observation resets."""
    sizes, delta, left, right = grid
    model = step(record, len(left), steps, derivatives)
    n = len(delta)
    ids = np.cumsum(np.r_[0, sizes[:-1]])
    starts = np.zeros((model.size1_in(0), n))
    initial = np.array(record["initial"])
    validate(initial.shape == (len(record["rates"]), len(ids)), "Wrong event initials")
    starts[: len(initial), ids] = initial
    if record["prepared"]:
        fixed = np.asarray(record["prepared"])
        validate(fixed.shape == (len(record["prepared"]), len(ids)), "Bad preparation")
        ports = np.repeat(fixed, sizes, axis=1)
        left = np.vstack((left, ports))
        right = np.vstack((right, ports))
    reset = np.zeros(n)
    reset[ids] = 1
    _, outputs = model.mapaccum(n)(
        0, starts, reset[None, :], delta[None, :], left, right
    )
    values = np.asarray(outputs)
    validate(np.isfinite(values).all(), "Nonfinite replay")
    return values


def assess(case, block, *, panel_only=False):
    events = block["events"]
    grid = schedule(case, events)
    scales = case["units"]
    targets = [case["names"][k] for k in case["y"]]
    observed = [np.concatenate([e["targets"][y][1:] for e in events]) for y in targets]
    scale = np.array([scales["scale"][y] for y in targets])[:, None]
    sd = np.array([scales["sd"][y] for y in targets])[:, None]
    nu, ny = len(case["u"]), len(targets)
    for slot, fit in case["models"].items():
        if panel_only and slot not in block["models"]:
            continue
        law = fit["equation"]
        out = integrate(law, grid, law["substeps"])
        validate(out.shape == (ny, len(grid[1])), "Output dimensions")
        residual = (out * scale - observed) / sd
        mse = math.fsum(
            np.mean(a**2) for a in np.split(residual, np.cumsum(grid[0])[:-1], axis=1)
        ) / len(events)
        error = abs(mse - fit["training"])
        validate(
            math.isclose(mse, fit["training"], rel_tol=1e-8, abs_tol=1e-10),
            "Loss disagreement " + slot,
        )
        gap = []
        if slot in block["models"]:
            curves = integrate(law, grid, fit["steps"], derivatives=True).reshape(
                nu, ny, -1
            )
            for row in block["models"][slot]["trace"]["rows"]:
                if row["source"] not in case["u"]:
                    continue
                i, j = case["u"].index(row["source"]), case["y"].index(row["target"])
                expected = np.asarray(row["series"]["free"])
                index = np.cumsum(np.r_[0, grid[0][:-1] + 1])
                values = np.delete(expected, index)
                validate(values.shape == curves[i, j].shape, "Wrong trace size")
                delta = np.max(np.abs(values - curves[i, j])) / max(
                    1, np.max(np.abs(values))
                )
                validate(delta < 1e-7, "Discrete sensitivity disagreement " + slot)
                gap.append(float(delta))
            validate(len(gap) == nu * ny, "Wrong input and target count")
        yield error, error / max(1.0, abs(fit["training"])), gap


def audit(data, series, *, panel_only=False):
    n = 0
    peak = 0.0
    scaled = 0.0
    errors = []
    for k, c in data["cases"].items():
        for loss, ratio, checks in assess(c, series[k], panel_only=panel_only):
            n += 1
            peak = max(peak, loss)
            scaled = max(scaled, ratio)
            errors.extend(checks)
    return {
        "fits": n,
        "max_absolute_nmse_difference": peak,
        "max_scaled_nmse_difference": scaled,
        "free_response_pairs": len(errors),
        "max_scaled_discrepancy": max(errors, default=None),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("sha256")
    cli.add_argument("--panel-only", action="store_true")
    args = cli.parse_args()
    raw = unpack(args.archive, args.sha256)
    print(
        json.dumps(
            audit(
                json.loads(raw["evidence.json"]),
                json.loads(raw["curves.json"]),
                panel_only=args.panel_only,
            ),
            indent=2,
        )
    )
