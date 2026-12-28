"""Identify affine changes of hidden coordinates consistent with shared preparation.

A common initial hidden state remains common under w=A z+B y+c precisely
when each row of B annihilates the observed initial differences. This tests
only preparation, not the dynamics, observability or feasibility of resets.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import accumulate

from scripts.independent_verifier.training import Training


def _reduce(rows: list[list[Fraction]]) -> tuple[dict[int, list[Fraction]], list[int]]:
    """Update a reduced row basis using exact arithmetic on the supplied starts."""
    base: dict[int, list[Fraction]] = {}
    witness = [0]
    origin = rows[0]
    for i, start in enumerate(rows[1:], 1):
        x = [a - b for a, b in zip(start, origin, strict=True)]
        for j, v in base.items():
            if x[j]:
                x = [a - x[j] * b for a, b in zip(x, v, strict=True)]
        k = next((j for j, val in enumerate(x) if val), None)
        if k is None:
            continue
        row = [v / x[k] for v in x]
        for j, v in base.items():
            if v[k]:
                base[j] = [a - v[k] * b for a, b in zip(v, row, strict=True)]
        base[k] = row
        witness.append(i)
        if len(base) == len(origin):
            break
    return base, witness


def design(names: list[str], events: list[str], starts: list[list[float]]) -> dict:
    """Return a null basis and a minimal set of initial variations."""
    if (
        not starts
        or not names
        or len(set(names)) != len(names)
        or len(starts) != len(events)
        or len(set(events)) != len(events)
        or any(len(r) != len(names) for r in starts)
    ):
        raise ValueError("Need distinct initial channels and events")
    if any(type(v) not in (int, float) for r in starts for v in r):
        raise ValueError("Need numeric initial values")
    try:
        data = [[Fraction(v) for v in row] for row in starts]
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError("Need finite initial values") from exc
    base, witness = _reduce(data)
    free = [i for i in range(len(names)) if i not in base]
    directions = []
    for j in free:
        vector = [Fraction(0)] * len(names)
        vector[j] = Fraction(1)
        for i, row in base.items():
            vector[i] = -row[j]
        directions.append(list(map(str, vector)))
    return {
        "assumption": "exact_observed_starts_and_shared_hidden_start_before_and_after",
        "scope": "fixed_affine_coordinate_changes",
        "targets": names,
        "events": len(events),
        "witness": [{"event": events[i], "values": starts[i]} for i in witness],
        "rank": len(base),
        "permitted_target_mixing_basis": directions,
        "minimum_additional_starts_for_full_rank": len(free),
        "vary_individually_if_feasible": [names[i] for i in free],
    }


def assess(data: Training) -> dict:
    """Use only the observed target starts in the sealed public training packet."""
    if data.brief.task.initialization != "common_hidden_preparation":
        raise ValueError("Shared hidden preparation is required")
    names = data.brief.task.names("targets")
    return design(
        names,
        [r["trajectory_id"] for r in data.rows],
        [[r["targets"][k][0] for k in names] for r in data.rows],
    )


def extend(plan: dict, panel: dict, model: dict, checks: dict) -> dict:
    """Scope the existing order bound, without making a new physical endorsement."""
    if checks["status"] != "ready":
        return {"status": "missing_coordinates"}
    if plan["permitted_target_mixing_basis"]:
        return {"status": "target_mixing_open"}
    keys = model["primary"]["coordinates"].keys()
    if len(keys) != 1:
        return {"status": "need_one_hidden_coordinate"}
    key = next(iter(keys))
    starts = list(accumulate(panel["lengths"], initial=0))[:-1]
    for frame in ("primary", "refined"):
        z = model[frame]["coordinates"][key]
        if len({z[i] for i in starts}) != 1:
            return {"status": "hidden_start_not_shared"}
    bounds = {}
    for name, row in checks["sensors"].items():
        test = row["participants"].get(key)
        if not test or "relaxed" not in test:
            continue
        floors = {}
        for resolution in ("fixed", "relaxed"):
            orders = test[resolution]["monotone"]
            best = min(orders.values(), key=lambda r: Fraction(r["exact_error"]))
            floors[resolution] = {
                "error": best["error"],
                "exact_error": best["exact_error"],
            }
        bounds[name] = floors
    return {
        "status": "order_bound_extends" if bounds else "no_linked_order_bound",
        "conditional_on": "shared_preparation_preserved_and_monotone_sensor",
        "participant": key,
        "lower_bounds": bounds,
    }
