"""Explain T2 training stops without overriding either production replay gate."""

from __future__ import annotations

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.revision_search import ResponseObjective
from autoformalism.research.staged_fit_search import Search


def _gap(engine: Search, left: list, right: list) -> dict:
    """Locate the largest absolute grid difference per target in training SDs."""
    by_target = {}
    for row, a, b in zip(engine.rows, left, right, strict=True):
        errors = np.abs(a - b) / engine.scale[:, None]
        for i, name in enumerate(engine.names):
            index = int(np.argmax(errors[i]))
            maximum = float(errors[i, index])
            if name not in by_target or maximum > by_target[name]["maximum"]:
                by_target[name] = {
                    "maximum": maximum,
                    "event": row.trajectory_id,
                    "time": float(row.time[index]),
                }
    worst = max(by_target, key=lambda k: by_target[k]["maximum"])
    return {"target": worst, **by_target[worst], "by_target": by_target}


def _minima(engine: Search, rows: list, predictions: list) -> tuple[dict, dict]:
    """Separate raw targets from offset-subtracted contributions."""
    offsets = engine.spec["evidence"].get("offsets", {})
    totals, components = {}, {}
    for i, name in enumerate(engine.names):
        totals[name] = float(min(np.min(y[i]) for y in predictions))
        if name in offsets:
            components[name] = float(
                min(
                    np.min(y[i] - row.auxiliaries[offsets[name]])
                    for y, row in zip(predictions, rows, strict=True)
                )
            )
    return totals, components


def _meal_failures(engine: Search, fit: dict, audit: dict, models: dict) -> dict:
    """Expand the existing conditional meal check into its separate causes."""
    rows = {r.trajectory_id: r for r in engine.rows}
    failures = {}
    for rule in engine.contract["directions"]:
        if rule["kind"] != "causal_response":
            continue
        source, target = rule["source"], rule["target"]
        for key, effect in audit["features"].get("remove_" + source, {}).items():
            reasons = []
            if effect["status"] != "scored":
                reasons.append(effect["reason"])
            else:
                if not effect["counterfactual_domain_passed"]:
                    reasons.append("domain")
                if effect["peak_delta"] <= max(
                    effect["maximum_effect_grid_difference"],
                    1e-8 * engine.scales[target],
                ):
                    reasons.append("nonpositive_or_unresolved")
            if not reasons:
                continue
            record = {
                "reasons": reasons,
                "peak_delta": effect.get("peak_delta"),
                "grid_difference": effect.get("maximum_effect_grid_difference"),
                "minima": {},
                "component_minima": {},
            }
            failures[key] = record
            row = rows[key]
            zero = row.model_copy(
                update={"inputs": row.inputs | {source: [0.0] * len(row.time)}}
            )
            for steps, model in models.items():
                try:
                    [(y, _)] = model.run(
                        [model.record(zero)], engine.vector(fit["parameters"])
                    )
                except ArithmeticError:
                    continue
                totals, parts = _minima(engine, [zero], [y])
                record["minima"][steps] = totals
                record["component_minima"][steps] = parts
    return failures


def diagnose(obj: ResponseObjective, point: dict) -> dict:
    """Replay one saved finite vector on its original fitting subset only."""
    e = obj.engine
    params = point["parameters"]
    if params.keys() != set(e.keys) or not np.isfinite(e.vector(params)).all():
        raise ValueError("Expected a complete finite parameter vector")
    endpoint = {"parameters": params}
    checked = e.replay(endpoint)
    result = {
        "replay_reasons": endpoint["replay_reasons"],
        "training_reasons": None,
        "meal_failures": {},
        "grid": {},
        "measured_minima": {},
        "measured_component_minima": {},
    }
    models, previous = {}, []
    for steps in (2, 4, 8, 16):
        model = solver._Rollout(e.graph, e.formula, e.names, steps)
        values = model.run([model.record(r) for r in e.rows], e.vector(params))
        current = [y for y, _ in values]
        if steps <= 4:
            models[str(steps)] = model
            totals, parts = _minima(e, e.rows, current)
            result["measured_minima"][str(steps)] = totals
            result["measured_component_minima"][str(steps)] = parts
        if previous:
            result["grid"][f"{steps // 2}/{steps}"] = _gap(e, previous, current)
        previous = current
    if checked is not None:
        fit, _ = checked
        audit = checks.training_checks(e.contract, e.spec, fit, e.train)
        result["training_reasons"] = audit["reasons"]
        result["meal_failures"] = _meal_failures(e, fit, audit, models)
    return result
