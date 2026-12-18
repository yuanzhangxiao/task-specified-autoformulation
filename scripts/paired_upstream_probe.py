"""Training-only direct-edge substitution with a matched interpolation control."""

import ast
from copy import deepcopy
from itertools import count
from math import isfinite

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash


def _redirect(graph: dict, formula: dict, row, source: str, target: str) -> tuple:
    """Feed only the indicated edge from a fresh, interpolated auxiliary."""
    taken = set(graph["variable_types"]) | set(formula["parameters"])
    taken.update(row.targets, row.auxiliaries, row.inputs, row.covariates)
    alias = next(f"probeSource{i}" for i in count() if f"probeSource{i}" not in taken)
    graph = deepcopy(graph)
    formula = deepcopy(formula)
    tree = RestrictedParser().parse(formula["equations"][target], location=target).tree
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == source:
            node.id = alias
    formula["equations"][target] = ast.unparse(tree)
    graph["sources"][target] = [
        alias if name == source else name for name in graph["sources"][target]
    ]
    return graph, solver.validate_formula(graph, formula), alias


def probe(spec: dict, fit: dict, train: list[dict], source: str, target: str) -> dict:
    """Replay a frozen fit with predicted and observed samples on one direct edge.

    The measured driver uses the whole training trajectory, including future
    readings between knots. Its result is only a conditional diagnostic.
    """
    rows = solver._rows(train, "train")
    names = sorted(rows[0].targets)
    if source == target or {source, target} - set(names):
        raise ValueError("Expected distinct measured source and target channels")
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    if (
        fit.get("status") != "fitted"
        or fit.get("graph_sha256") != content_hash(graph)
        or fit.get("formula_sha256") != content_hash(formula)
    ):
        raise ValueError("Fit identity differs from graph or formula")
    params = fit["parameters"]
    if (
        params.keys() != formula["parameters"].keys()
        or not all(isfinite(v) for v in params.values())
        or fit["scales"].keys() != set(names)
        or not all(isfinite(v) and v > 0 for v in fit["scales"].values())
    ):
        raise ValueError("Invalid fitted parameters or training scales")
    active = solver._effective_sources(graph, formula, params)
    if active != fit["effective_sources"] or source not in active.get(target, ()):
        raise ValueError("Expected a verified, active direct edge")
    scales = np.array([fit["scales"][name] for name in names])
    steps = fit.get("rk4_substeps", 2)
    gaps = {}
    result = {
        "training_only": True,
        "diagnostic_only": True,
        "source": source,
        "target": target,
        "substeps": list(solver.replay_grid(steps)),
        "maximum_scaled_grid_difference": gaps,
    }

    def replay(label, model_graph, model_formula, events):
        report = solver._check_grid(
            model_graph,
            model_formula,
            events,
            params,
            names,
            scales,
            curves=True,
            substeps=steps,
        )
        if report["status"] != "scored":
            raise ValueError(f"{label} replay failed: {report['status']}")
        gaps[label] = report["maximum_scaled_grid_difference"]
        result[label] = {
            c["trajectory_id"]: c["predicted"][target] for c in report["curves"]
        }
        return report["curves"]

    baseline = replay("baseline", graph, formula, rows)
    modified, equations, alias = _redirect(graph, formula, rows[0], source, target)
    # Both grids receive the same knot values. The interpolation control samples
    # the baseline fine-grid prediction on exactly the measurement grid.
    for label, channel in (
        ("interpolated", "predicted"),
        ("observed_driver", "observed"),
    ):
        forced = [
            row | {"auxiliaries": row["auxiliaries"] | {alias: curve[channel][source]}}
            for row, curve in zip(train, baseline, strict=True)
        ]
        replay(label, modified, equations, solver._rows(forced, "train"))
    return result
