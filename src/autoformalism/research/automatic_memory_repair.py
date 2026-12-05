"""Nominate matched one-memory revisions using only upstream training decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real

from autoformalism.staged_topology import content_hash


def _scalar_start(model: Mapping, carrier: str) -> dict:
    """Keep the fitted scalar forecast and discard score and optimizer metadata."""
    target = model["target"]
    if (
        not isinstance(target, str)
        or not target
        or model.get("kind", "scalar") != "scalar"
    ):
        raise ValueError("Expected one fitted scalar target")
    term_list = []
    for term in model["terms"]:
        coefficient = term["coefficient"]
        if (
            not isinstance(coefficient, Real)
            or isinstance(coefficient, bool)
            or not isfinite(coefficient)
        ):
            raise ValueError("A scalar start needs finite fitted coefficients")
        value = float(coefficient)
        term_list.append(
            {
                "kind": term["kind"],
                "channels": list(term["channels"]),
                "coefficient": value if value else 0.0,
            }
        )
    return {"id": carrier, "target": target, "terms": term_list}


def nominate_memory_repairs(
    *,
    original_id: str,
    decision: Mapping,
    entries: Mapping[str, dict],
    models: Mapping[str, dict],
    drivers: Sequence[str],
    triggered: bool,
    memory_cost: int = 4,
    max_total_cost: int | None = None,
) -> dict:
    """Expand every affordable scalar minimum plus the original comparison model.

    The caller supplies a training-only trigger, a verified upstream minimum-cost
    decision, its catalogue, associated fitted models and public exogenous driver
    names. No trajectory, event score, validation selection or model output is
    used here. One revision adds the same stable lag family for each driver. The
    runner fits each scalar refit and each lag from the same inherited vector
    under its registered objective and optimizer allowance; retain costs no fit.

    A tie set must be complete. Co-minimal scalar structures keep all distinct
    fitted starts. Exact duplicate starts share work and preserve their endpoint
    IDs. A total-cost cap, if supplied, includes the upstream parent edit cost.
    """
    if type(triggered) is not bool:
        raise ValueError("Require an explicit training trigger")
    if type(memory_cost) is not int or memory_cost <= 0:
        raise ValueError("Memory edits need a positive integer cost")
    if max_total_cost is not None and (
        type(max_total_cost) is not int or max_total_cost < 0
    ):
        raise ValueError("Expected a nonnegative total edit budget")
    if (
        not isinstance(drivers, Sequence)
        or isinstance(drivers, (str, bytes))
        or any(not isinstance(n, str) or not n for n in drivers)
        or len(set(drivers)) != len(drivers)
    ):
        raise ValueError("Expected distinct public driver names")
    result = {
        "status": "abstained",
        "eligible_parents": [],
        "skipped": {},
        "starts": {},
        "actions": {},
    }
    if not triggered:
        return result | {"reason": "training_trigger_absent"}
    if not drivers:
        return result | {"reason": "no_public_drivers"}
    if decision["certified"] is not True:
        return result | {"reason": "upstream_minima_uncertified"}
    minima = decision["adequate"]
    if decision["status"] == "no_adequate_repair" and minima == []:
        return result | {"reason": "no_upstream_adequate_endpoint"}
    minimum_cost = decision["minimum_cost"]
    if (
        decision["status"] != "minimum_found"
        or decision["minimum_cost_certified"] is not True
        or type(minimum_cost) is not int
        or minimum_cost < 0
        or not isinstance(minima, list)
        or not minima
        or len(set(minima)) != len(minima)
    ):
        raise ValueError("Inconsistent certified upstream decision")
    original = entries[original_id]
    if (original["carrier"], original["kind"], original["cost"]) != (
        original_id,
        "scalar",
        0,
    ):
        raise ValueError("The original comparison must be the zero-edit scalar parent")

    for name in sorted(minima):
        entry = entries[name]
        if entry["cost"] != minimum_cost:
            raise ValueError("Upstream minimum disagrees with catalogue cost")
        if entry["kind"] != "scalar":
            result["skipped"][name] = "requires_scalar_carrier"
        elif max_total_cost is not None and minimum_cost + memory_cost > max_total_cost:
            result["skipped"][name] = "outside_total_edit_budget"
        else:
            result["eligible_parents"].append(name)
    if not result["eligible_parents"]:
        return result | {"reason": "no_affordable_scalar_minimum"}

    target = models[original_id]["target"]
    if target in drivers:
        raise ValueError("A forecast target cannot be an exogenous memory driver")
    ordered_parents = [
        original_id,
        *sorted(set(result["eligible_parents"]) - {original_id}),
    ]
    for name in ordered_parents:
        entry = entries[name]
        model = _scalar_start(models[name], entry["carrier"])
        if model["target"] != target:
            raise ValueError("Cannot compare starts with different target coordinates")
        signature = sorted(
            (t["kind"], t["channels"], t["coefficient"]) for t in model["terms"]
        )
        key = content_hash([entry["carrier"], target, signature])
        start = result["starts"].setdefault(
            key,
            {
                "carrier": entry["carrier"],
                "model": model,
                "endpoint_ids": [],
                "roles": [],
                "parent_cost": entry["cost"],
            },
        )
        start["endpoint_ids"].append(name)
        if name == original_id:
            start["roles"].append("original_control")
        if name in minima and "minimum" not in start["roles"]:
            start["roles"].append("minimum")

    for start_id, start in result["starts"].items():
        operations = [("retain", []), ("scalar", [])]
        operations.extend(("lag", [n]) for n in sorted(drivers))
        for kind, sources in operations:
            added = memory_cost if kind == "lag" else 0
            action_id = content_hash([start_id, kind, sources])
            result["actions"][action_id] = {
                "start": start_id,
                "carrier": start["carrier"],
                "kind": kind,
                "drivers": sources,
                "cost": start["parent_cost"] + added,
                "added_cost": added,
            }
    return result | {
        "status": "nominated",
        "reason": "training_trigger_and_complete_minima",
    }
