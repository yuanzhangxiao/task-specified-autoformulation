"""Pair two threshold fluxes using directed, prompt-bound volume balances.

The public roles supply the direction, area conversions and initial readings.
Local positive-excess power laws and the exponent interval [1, 2] are search
assumptions. The numerical interval screen and equation builder are shared
with the earlier experiment.
"""

from __future__ import annotations

import numpy as np

from autoformalism.rebuttal import basin_algebra as algebra
from autoformalism.research.discovery_transfers import (
    _flux,
    _Law,
    _Store,
    generate_pairs,
)
from autoformalism.research.trajectory_function_fitting import (
    _Rollout,
    _rows,
    replay_grid,
    validate_formula,
)
from autoformalism.search.topology_compatibility import CompleteTrajectory


def _stores(contract: dict, row: CompleteTrajectory) -> tuple[_Store, _Store]:
    """Require disjoint public bindings and one latent source level."""
    roles = contract["balance"]
    source, sink = (_Store(**roles[name]) for name in ("source", "sink"))
    # The legacy prose reader supplies one surveyed reporting threshold.
    # These contextual fields are available but play no part in either flux.
    context = roles["context"] if "context" in roles else [roles["warning"]]
    fixed = {
        source.area,
        source.threshold,
        source.initial,
        sink.area,
        sink.threshold,
        *context,
    }
    if (
        len(fixed) != 5 + len(context)
        or fixed != row.covariates.keys()
        or source.inflow == sink.inflow
        or {source.inflow, sink.inflow} != row.inputs.keys()
        or {sink.level} != row.targets.keys()
        or sink.initial != sink.level
        or row.auxiliaries
        or source.level in row.inputs | row.covariates | row.targets
    ):
        raise ValueError("Balance roles do not match public channels")
    return source, sink


def _graph(source: _Store, sink: _Store) -> dict:
    """The same source head drives the sender loss and receiver gain."""
    stores = source, sink
    heads = {s.level: {s.level, s.threshold} for s in stores}
    return {
        "variable_types": {s.level: "differential" for s in stores},
        "sources": {
            s.level: sorted({s.inflow, s.area} | heads[s.level] | heads[source.level])
            for s in stores
        },
        "initializers": {
            s.level: {"mode": "observed_initial", "channel": s.initial} for s in stores
        },
    }


def generate(contract: dict, rows: list[dict]) -> list[dict]:
    """Rank all supported pairs by duration-weighted training balance error."""
    training = _rows(rows, "train")
    if not contract.get("balance"):
        return []
    return generate_pairs(_stores(contract, training[0]), training)


def _fluxes(source: _Store, sink: _Store, formula: dict) -> dict[str, str]:
    """Recover both volume fluxes independently of family and ranking labels.

    Subtract each area-weighted derivative from its supply. The first residual
    must be the source law. Their sum must be the sink law alone, so even a
    one-sided area error that happens to fit one event cannot pass.
    """
    parameters = formula["parameters"]
    total = {}
    result = {}
    for store in (source, sink):
        rhs = algebra.formal(algebra.expanded(formula["equations"][store.level], {}))
        rate = algebra.multiply(algebra.atom(store.area), rhs)
        total = algebra.add(total, algebra.atom(store.inflow), algebra.scale(rate, -1))
        gain = parameters.get(f"gain_{store.level}", 0)
        if not gain:
            raise ValueError(f"Inactive discharge from {store.level}")
        free = f"shape_{store.level}" in parameters
        for power in (1.5,) if free else (1.0, 1.25, 1.5, 1.75, 2.0):
            expression = _flux(store, _Law(power, gain, 0, free), {})
            if total == algebra.formal(algebra.expanded(expression, {})):
                result[store.level] = expression
                break
        else:
            raise ValueError(f"Unverified volume balance or threshold at {store.level}")
    return result


def _grid(
    source: _Store,
    sink: _Store,
    events: list[CompleteTrajectory],
    graph: dict,
    formula: dict,
    steps: int,
) -> dict:
    """Bound storage gain by integrated supply on free rollouts."""
    model = _Rollout(graph, formula, [sink.level], steps)
    params = [formula["parameters"][name] for name in model.parameters]
    values = model.run([model.record(r) for r in events], params)
    minima = dict.fromkeys(model.states, float("inf"))
    excess = 0.0
    for row, (_, states) in zip(events, values, strict=True):
        storage = np.zeros(len(row.time))
        inflow = np.zeros(len(row.time))
        for store in (source, sink):
            if row.covariates[store.area] <= 0 or row.covariates[store.threshold] < 0:
                raise ValueError("Invalid storage area or threshold")
            if min(row.inputs[store.inflow]) < 0:
                raise ValueError("Expected nonnegative supply")
            depth = states[model.states.index(store.level)]
            minima[store.level] = min(minima[store.level], float(depth.min()))
            storage += row.covariates[store.area] * depth
            inflow += row.inputs[store.inflow]
        supplied = np.diff(row.time) * (inflow[1:] + inflow[:-1]) / 2
        excess = max(excess, float((np.diff(storage) - supplied).max()))
    return {
        "substeps": steps,
        "minimum_levels": minima,
        "maximum_storage_gain_above_inflow": excess,
        "passed": min(minima.values()) >= -1e-10 and excess <= 1e-8,
    }


def checks(
    contract: dict,
    rows: list[dict],
    fitted: dict,
    *,
    split: str = "train",
    substeps: int = 2,
) -> dict:
    """Audit the graph and formula with fitted values in formula.parameters."""
    if split not in ("train", "val"):
        raise ValueError("Expected train or val for balance verification")
    events = _rows(rows, split)
    if not contract.get("balance"):
        return {"passed": False, "reasons": ["No directed balance declared"]}
    source, sink = _stores(contract, events[0])
    graph = fitted["graph"]
    if graph != _graph(source, sink):
        return {"passed": False, "reasons": ["Changed balance graph or initialization"]}
    try:
        formula = validate_formula(graph, fitted["formula"])
        fluxes = _fluxes(source, sink, formula)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            grids = [
                _grid(source, sink, events, graph, formula, steps)
                for steps in replay_grid(substeps)
            ]
    except (ValueError, ArithmeticError) as exc:
        return {"passed": False, "reasons": [str(exc)]}
    passed = all(grid["passed"] for grid in grids)
    return {
        "passed": passed,
        "reasons": [] if passed else ["Negative level or excess storage gain"],
        "volume_fluxes": fluxes,
        "grids": grids,
    }
