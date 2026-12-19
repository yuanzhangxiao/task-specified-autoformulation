"""Post-selection explanations of a single matched input change.

The first outgoing edges of the changed signal are partitioned by whether
their receiving equation can reach a protected output. This partition describes
a fitted graph. Shared routes can affect the other target by several paths.
Hybrid edge exposures need not be physically attainable.
"""

from __future__ import annotations

import ast
from copy import deepcopy

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver

from . import measure, structure


def upstream(graph: dict, targets: list[str]) -> set[str]:
    """Dynamic and algebraic ancestors. Measured starts are matched."""
    required = set()
    queue = list(targets)
    while queue:
        name = queue.pop()
        if name in graph["sources"] and name not in required:
            required.add(name)
            queue.extend(graph["sources"][name])
    return required


def _split(model, driver, other):
    g, f = deepcopy((model["spec"]["graph"], model["spec"]["formula"]))
    shared = upstream(g, other)
    label = "splitRoute"
    taken = (
        set(g["sources"])
        | set(f["parameters"])
        | {k for items in model["layout"].values() for k in items}
    )
    while label in taken:
        label += "x"
    groups = {"private": [], "upstream": []}
    parser = RestrictedParser()
    for name, edges in g["sources"].items():
        if driver not in edges:
            continue
        if name in shared:
            groups["upstream"].append(name)
            continue
        groups["private"].append(name)
        g["sources"][name] = sorted((set(edges) - {driver}) | {label})
        tree = parser.parse(f["equations"][name], location=name).tree
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == driver:
                node.id = label
        f["equations"][name] = ast.unparse(tree.body)
    return g, solver.validate_formula(g, f), label, groups


def attribute(
    model: dict, rows: list[dict], curves: dict, pair: dict, other: list[str]
) -> dict:
    """Average the increments in both switching orders and retain the interaction."""
    structure.verify(model)
    if (
        not other
        or not set(other) < set(model["contract"]["targets"])
        or pair["target"] in other
    ):
        raise ValueError("Expected distinct focal and protected targets")
    driver = pair["driver"]
    src = {r["trajectory_id"]: r for r in rows}
    on, off = src[pair["on"]], src[pair["off"]]
    if (
        on["time"] != off["time"]
        or on["covariates"] != off["covariates"]
        or on["auxiliaries"] != off["auxiliaries"]
        or any(on["targets"][y][0] != off["targets"][y][0] for y in on["targets"])
        or on["inputs"][driver][0] != off["inputs"][driver][0]
        or {k for k in on["inputs"] if on["inputs"][k] != off["inputs"][k]} != {driver}
    ):
        raise ValueError("This comparison is not an isolated matched input change")
    graph, formula, label, groups = _split(model, driver, other)
    fit = model["fit"]
    names = sorted(fit["scales"])
    states = [(off, off), (on, off), (off, on), (on, on)]
    custom = [
        dict(
            off,
            trajectory_id=f"train_split_{i}",
            inputs=off["inputs"]
            | {label: x["inputs"][driver], driver: z["inputs"][driver]},
        )
        for i, (x, z) in enumerate(states)
    ]
    train = solver._rows(custom, "train")
    values = []
    for steps in solver.replay_grid(fit["rk4_substeps"]):
        r = solver._Rollout(graph, formula, names, steps)
        a = r.run(
            [r.record(row) for row in train],
            [fit["parameters"][j] for j in r.parameters],
        )
        values.append(np.stack([q for q, _ in a]))
    scale = np.array([fit["scales"][y] for y in names])[None, :, None]
    if np.max(abs(values[0] - values[1]) / scale) > 0.01:
        raise ValueError("Unresolved diagnostic replay")
    f0, fx, fz, fb = values[-1]
    for name, y in enumerate(names):
        for what, s in [(f0, off), (fb, on)]:
            original = curves[s["trajectory_id"]]["predicted"][y]
            if not np.allclose(
                what[name], original, rtol=1e-10, atol=1e-10 * fit["scales"][y]
            ):
                raise ValueError("Hybrid calculation did not recover its endpoints")
        if y in other and (
            not np.array_equal(f0[name], fx[name])
            or not np.array_equal(fb[name], fz[name])
        ):
            raise ArithmeticError("Private change affected protected output")
    y = names.index(pair["target"])
    private = (fx[y] - f0[y] + fb[y] - fz[y]) * 0.5
    shared = (fz[y] - f0[y] + fb[y] - fx[y]) * 0.5
    nonlinear = fb[y] - fz[y] - fx[y] + f0[y]
    _, observed, forecast = measure.changes(pair, curves)
    if not np.allclose(
        (private + shared)[pair["start"] :],
        forecast,
        rtol=1e-9,
        atol=fit["scales"][pair["target"]] * 1e-10,
    ):
        raise ArithmeticError("Attribution failed to add up")
    k = int(np.argmax(abs(observed))) + pair["start"]
    return {
        "edges": {key: sorted(v) for key, v in groups.items()},
        "observed_peak_time": off["time"][k],
        "at_peak": {"private": float(private[k]), "upstream": float(shared[k])},
        "private": private.tolist(),
        "upstream": shared.tolist(),
        "max_interaction": float(np.max(abs(nonlinear))),
    }
