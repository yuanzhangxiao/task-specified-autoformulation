"""Break down changes in an additive insulin drive on the fitted training rollout."""

from __future__ import annotations

import ast

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from autoformalism.research.trajectory_function_fitting import _Rollout, replay_grid


def components(expression: str, params: dict, points: dict) -> dict:
    """Calculate source contributions before clipping, keeping signs and units.

    Differencing one input at a time is exact for an additive drive. Reject
    interactions rather than assigning a cross term to more than one channel.
    """
    import casadi as ca

    parser = RestrictedParser()
    tree = parser.parse(expression, location="I").tree
    floors = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.func.id == "max"
    ]
    if (
        len(floors) != 1
        or not isinstance(floors[0].args[0], ast.Constant)
        or floors[0].args[0].value != 0
    ):
        raise ValueError("Expected a single zero floor")
    drive = parser.parse(ast.unparse(floors[0].args[1]), location="drive")
    names = sorted(drive.symbols - params.keys())
    if not names or not set(names) <= points.keys():
        raise ValueError("Missing drive sources")

    def inspect(node):
        if isinstance(node, ast.Name):
            return {node.id} if node.id in names else set()
        used = set().union(*(inspect(c) for c in ast.iter_child_nodes(node)))
        if len(used) > 1:
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, (ast.Add, ast.Sub)):
                    return used
                if isinstance(node.op, ast.Mult) and any(
                    isinstance(x, ast.Constant) for x in (node.left, node.right)
                ):
                    return used
            raise ValueError("Nonadditive drive")
        return used

    inspect(drive.tree.body)
    first = {n: float(points[n][0]) for n in names}
    last = {n: float(points[n][1]) for n in names}

    def value(x):
        return float(_translate(ca, drive, params | x))

    x, y = value(first), value(last)
    shifts = {n: value(first | {n: v}) - x for n, v in last.items()}
    if not np.isclose(sum(shifts.values()), y - x, atol=1e-8, rtol=1e-10):
        raise ValueError("Drive decomposition failed")
    target = max(0.0, y) - max(0.0, x)
    output = float(points["I"][1] - points["I"][0])
    return {
        "source_changes": shifts,
        "floor_adjustment": target - (y - x),
        "drive_change": target,
        "tracking_difference": output - target,
        "predicted_change": output,
    }


def explain(engine, event: str, data: dict, params: dict) -> dict:
    """Use simulated states and supplied auxiliaries, on the finer replay grid."""
    row = next(r for r in engine.rows if r.trajectory_id == event)
    if any(row.inputs[engine.spec["revision"]["driver"]]):
        raise ValueError("Input forcing is active")
    flow = _Rollout(
        engine.graph, engine.formula, engine.names, replay_grid(engine.substeps)[1]
    )
    _, states = flow.run([flow.record(row)], engine.vector(params))[0]
    drivers = row.auxiliaries | dict(zip(flow.states, states, strict=True))
    spans = {"rise": data["window_minutes"][:2], "recovery": data["window_minutes"][1:]}
    drop = data["diagnostic_only"]["observed_pre_peak_drop"]
    if drop:
        spans["earlier_drop"] = drop["minutes"]
    result = {}
    for name, times in spans.items():
        i, j = [row.time.index(t) for t in times]
        readings = {k: (v[i], v[j]) for k, v in drivers.items()}
        y = row.targets["I"]
        shifts = components(engine.formula["equations"]["I"], params, readings)
        result[name] = {
            "minutes": times,
            "observed_change": float(y[j] - y[i]),
            **shifts,
        }
    if not np.allclose(
        [result[k]["predicted_change"] for k in ("rise", "recovery")],
        data["predicted_changes"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Drive and replay clocks disagree")
    # Measured targets are used solely for this retrospective comparison.
    result["peak_times"] = {
        k: {
            "observed": float(row.time[np.argmax(row.targets[k])]),
            "generated": float(row.time[np.argmax(drivers[k])]),
        }
        for k in ("Gp", "I")
    }
    return result
