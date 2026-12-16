"""Single observed store with an explicit prohibition on incoming transfers.

The interpreter supplies the local roles. Only the measured level's own
inflow, area and threshold may enter its equation. Use the same positive
excess discharge hypotheses and training interval screen as coupled stores.
"""

from __future__ import annotations

import numpy as np
from pydantic import TypeAdapter

from autoformalism.rebuttal import basin_algebra as algebra
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.discovery_checks import MEAN_LIMIT, _histories
from autoformalism.research.discovery_transfers import (
    _Event,
    _flux,
    _Law,
    _laws,
    _Store,
)
from autoformalism.schemas.base import Identifier
from autoformalism.search.topology_compatibility import CompleteTrajectory


def _bind(contract: dict, events: list[CompleteTrajectory]) -> _Store:
    """Resolve one observed level from the declared local survey and forcing."""
    roles = contract.get("isolated_store")
    if not isinstance(roles, dict) or set(roles) != {
        "level",
        "initial",
        "inflow",
        "threshold",
        "area",
    }:
        raise ValueError("Incomplete isolated store roles")
    store = _Store(**TypeAdapter(dict[str, Identifier]).validate_python(roles))
    row = events[0]
    if (
        contract.get("mode") != "isolated"
        or contract.get("balance")
        or contract["targets"] != [store.level]
        or contract["required_inputs"] != [store.inflow]
        or store.initial != store.level
        or row.targets.keys() != {store.level}
        or store.inflow not in row.inputs
        or store.threshold == store.area
        or not {store.threshold, store.area} <= row.covariates.keys()
    ):
        raise ValueError("Isolated store roles do not match public channels")
    for row in events:
        if row.covariates[store.area] <= 0:
            raise ValueError("Expected positive local storage area")
        if (
            min(
                row.covariates[store.threshold],
                row.targets[store.level][0],
                min(row.inputs[store.inflow]),
            )
            < 0
        ):
            raise ValueError("Expected nonnegative threshold, initial level and supply")
    return store


def _supply(store: _Store, row: CompleteTrajectory) -> np.ndarray:
    """Volume supplied between consecutive piecewise-linear knots."""
    rate = np.asarray(row.inputs[store.inflow])
    return np.diff(row.time) * (rate[1:] + rate[:-1]) / 2


def _event(store: _Store, row: CompleteTrajectory) -> _Event:
    """Use all intervals for outlet screening when no transfer is possible."""
    supply = _supply(store, row)
    area = row.covariates[store.area]
    level = np.asarray(row.targets[store.level])
    excess = level - row.covariates[store.threshold]
    return _Event(
        dt=np.diff(row.time),
        supply=supply,
        net_outflow=supply - area * np.diff(level),
        excess=excess,
        source_volume=float(excess[0] * area),
        source_area=area,
        isolated=np.ones(len(supply), dtype=bool),
    )


def _graph(store: _Store) -> dict:
    """A measured initial value and no nonlocal or hidden dependencies."""
    y = store.level
    return {
        "variable_types": {y: "differential"},
        "sources": {y: sorted([y, store.inflow, store.area, store.threshold])},
        "initializers": {y: {"mode": "observed_initial", "channel": y}},
    }


def _balance(store: _Store, spec: dict, fit: dict | None) -> dict:
    """Check the volume equation and active outlet, ignoring proposal labels."""
    graph = _graph(store)
    if spec["graph"] != graph:
        raise ValueError("Unexpected local dependencies or initialization")
    formula = spec["formula"]
    if fit is not None:
        if fit.get("status", "fitted") != "fitted":
            raise ValueError("Local fit failed")
        formula = formula | {"parameters": fit["parameters"]}
    formula = solver.validate_formula(graph, formula)
    params = formula["parameters"]
    y = store.level
    gain = params.get(f"gain_{y}", 0)
    if not gain:
        raise ValueError("Inactive local discharge")
    rate = algebra.formal(algebra.expanded(formula["equations"][y], {}))
    outlet = algebra.add(
        algebra.atom(store.inflow),
        algebra.scale(algebra.multiply(algebra.atom(store.area), rate), -1),
    )
    free = f"shape_{y}" in params
    for power in (1.5,) if free else (1.0, 1.25, 1.5, 1.75, 2.0):
        expected = _flux(store, _Law(power, gain, 0, free), {})
        if outlet == algebra.formal(algebra.expanded(expected, {})):
            return formula
    raise ValueError("Unverified local volume balance or threshold")


def checks(
    contract: dict, spec: dict, fit: dict | None, rows: list[dict], split: str = "train"
) -> list[str]:
    """Require nonnegative storage and no gain beyond the supplied volume."""
    if split not in ("train", "val"):
        raise ValueError("Expected train or val")
    events = solver._rows(rows, split)
    try:
        store = _bind(contract, events)
        formula = _balance(store, spec, fit)
        for steps in solver.replay_grid((fit or {}).get("rk4_substeps", 2)):
            model = solver._Rollout(spec["graph"], formula, [store.level], steps)
            params = [formula["parameters"][p] for p in model.parameters]
            values = model.run([model.record(r) for r in events], params)
            for row, (levels, _) in zip(events, values, strict=True):
                change = row.covariates[store.area] * np.diff(levels[0])
                if levels.min() < -1e-10 or np.any(change > _supply(store, row) + 1e-8):
                    return ["Negative level or excess local storage gain"]
    except (ArithmeticError, ValueError) as exc:
        return [str(exc)]
    return []


def generate(contract: dict, rows: list[dict], limit: int) -> dict:
    """Profile isolated outlet laws, then screen each whole training rollout."""
    if limit < 1:
        raise ValueError("Expected a positive fit limit")
    rows = sorted(rows, key=lambda r: r["trajectory_id"])
    training = solver._rows(rows, "train")
    store = _bind(contract, training)
    events = [_event(store, r) for r in training]
    duration = sum(float(e.dt.sum()) for e in events)
    laws = sorted(_laws(events), key=lambda law: (law.error, law.free))
    graph = _graph(store)
    y = store.level
    levels = np.concatenate([r.targets[y] for r in training])
    scale = {y: max(float(levels.std()), 1e-8)}
    history = _histories(graph, rows, scale)
    counts = {"generated": len(laws), "preflight failed": 0, "selected for fit": 0}
    shortlist = []
    for law in laws:
        params = {}
        rhs = f"({store.inflow} - {_flux(store, law, params)}) / {store.area}"
        formula = {"equations": {y: rhs}, "parameters": params, "initializers": {}}
        spec = {
            "family": f"isolated-outlet-{'free' if law.free else law.power}",
            "graph": graph,
            "formula": solver.validate_formula(graph, formula),
            "evidence": {
                "external_outlet": y,
                "power_starts": [law.power],
                "balance_rate_rmse": float(np.sqrt(law.error / duration)),
                "assignments": [],
            },
        }
        reasons = checks(contract, spec, None, rows)
        if history["post_initial_nmse_lower_bound"] > MEAN_LIMIT:
            reasons.append("identical histories preclude the mean objective")
        if reasons:
            counts["preflight failed"] += 1
            continue
        audit = {
            "public": {"valid": True},
            "reasons": [],
            "histories": history,
            "strict_pointwise_excluded": history["pointwise_conflict"],
        }
        shortlist.append({"spec": spec, "preflight": audit})
        if len(shortlist) == limit:
            break
    counts["selected for fit"] = len(shortlist)
    return {
        "menu": {
            "signals": [store.inflow],
            "outputs": [y],
            "constraint": "no transfer",
        },
        "counts": {"isolated outlet": counts},
        "shortlist": shortlist,
    }
