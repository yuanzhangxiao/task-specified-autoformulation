"""Fit bounded terminal proposals against the frozen common-initial screen."""

from __future__ import annotations

import re
from math import log
from numbers import Real

import numpy as np

from autoformalism.research import readout_discovery as d
from autoformalism.research.initial_order_witness import fit_ordered
from autoformalism.research.readout_terms import Atom, compile_terms
from autoformalism.research.staged_fit_search import Search
from autoformalism.research.trajectory_function_fitting import validate_formula


def _panel(e: Search, ctx: d.Context, shared: dict) -> tuple[float, list, dict]:
    """Bind the common median, timescales and candidate signals to this panel."""
    initial = float(np.median([r.targets[ctx.source][0] for r in e.rows]))
    t = np.asarray(e.rows[0].time)
    dt = t[1] - t[0]
    if (
        dt <= 0
        or not np.allclose(np.diff(t), dt)
        or any(
            not np.allclose(np.asarray(r.time) - r.time[0], t - t[0]) for r in e.rows
        )
    ):
        raise ValueError("Inconsistent training grids")
    grid = np.geomspace(2 * dt, t[-1] - t[0], 25).tolist()
    scales = shared.get("scales")
    if (
        shared.get("ids") != [r.trajectory_id for r in e.rows]
        or shared.get("folds") != []
        or not isinstance(shared.get("initial"), float)
        or shared["initial"] != initial
        or shared.get("grid") != grid
        or not isinstance(scales, dict)
        or scales.get(d.LAG) != 1.0
        or not scales.keys() <= {d.LAG, *ctx.neighbours}
        or any(
            isinstance(v, bool) or not isinstance(v, Real) or not 0 < v < np.inf
            for v in scales.values()
        )
    ):
        raise ValueError("Expected the matching common-initial training screen")
    return initial, grid, {k: float(v) for k, v in scales.items() if k != d.LAG}


def _batch(
    proposals: dict[str, list[str]], names: tuple[str, ...]
) -> dict[str, list[Atom]]:
    """Parse the whole batch before a single candidate reaches numerical fitting."""
    if (
        not isinstance(proposals, dict)
        or not 1 <= len(proposals) <= 6
        or any(
            not isinstance(k, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", k)
            for k in proposals
        )
    ):
        raise ValueError("Expected one to six labeled proposals")
    batch = {k: compile_terms(proposals[k], names) for k in sorted(proposals)}
    if len({tuple(terms) for terms in batch.values()}) != len(batch):
        raise ValueError("Duplicate canonical support")
    return batch


def _materialize(
    e: Search,
    ctx: d.Context,
    params: dict,
    initial: float,
    scales: dict,
    terms: list[Atom],
    best: dict,
) -> tuple[dict, dict]:
    """Render validated atoms only, retaining every upstream parameter and state."""
    spec = d._with_lag(e.spec, ctx, initial)
    graph, f, evidence = spec["graph"], spec["formula"], spec["evidence"]
    additions = {d.RATE: -log(best["tau"])}
    additions.update(zip(d.GAINS[: 1 + len(terms)], best["gains"], strict=True))
    for k in ctx.old_keys:
        del f["parameters"][k]
    f["parameters"].update(additions)
    point = {
        k: float(v) for k, v in params.items() if k not in ctx.old_keys
    } | additions

    bindings = {"H": d.LAG} | {k: f"({k}/{v})" for k, v in scales.items()}
    parts = [ctx.offset, f"abs({d.GAINS[0]})"]
    for j, term in enumerate(terms, 1):
        parts.append(f"abs({d.GAINS[j]})*({term.render(bindings)})")
    f["equations"][ctx.target] = "+".join(parts)
    signals = set().union(*(term.symbols for term in terms)) - {"H"}
    graph["sources"][ctx.target] = sorted({ctx.offset, d.LAG, *signals})
    for item in evidence["assignments"]:
        if item["requirement_id"] == ctx.rule:
            item["memory_states"] = [d.LAG]
    evidence.get("screen_by_target", {}).pop(ctx.target, None)
    validate_formula(graph, f)
    return spec, point


def extend(
    e: Search,
    params: dict,
    extra: list,
    caps: np.ndarray,
    shared: dict,
    proposals: dict[str, list[str]],
) -> dict[str, dict]:
    """Give each support the same ordered gain fit on each of 25 common lags.

    The measured terminal channel provides the initial ordering and post-initial
    objective. Extra schedules impose floors only. All evidence is conditional on
    fixed upstream parameters. Callers still need independent full-graph replay.
    """
    ctx = d.context(e)
    n = len(e.rows)
    if any(not r.trajectory_id.startswith("train_") for r in extra):
        raise ValueError("Only training schedules are permitted")
    caps = np.asarray(caps)
    if (
        caps.shape != (n,)
        or caps.dtype.kind not in "iuf"
        or not np.isfinite(caps).all()
        or min(caps) < 0
    ):
        raise ValueError("Invalid event budgets")
    if any(isinstance(v, bool) or not isinstance(v, Real) for v in params.values()):
        raise ValueError("Invalid parent parameter vector")
    initial, grid, scales = _panel(e, ctx, shared)
    batch = _batch(proposals, tuple(sorted(scales)))
    observed = e.obs[e.names.index(ctx.target)].reshape(n, -1)
    sd = e.scales[ctx.target]
    results = {
        key: {
            "terms": [t.key for t in terms],
            "attempts": 0,
            "inactive": 0,
            "unresolved": 0,
            "best": None,
            "spec": None,
        }
        for key, terms in batch.items()
    }
    atoms = set().union(*batch.values())
    for tau, data in d._simulations(e, ctx, params, extra, grid, initial):
        if tau == grid[0]:
            # Exact same eligibility and normalization as the frozen screen.
            rms = {
                k: float(np.sqrt(np.mean(data[k][: observed.size] ** 2)))
                for k in ctx.neighbours
                if np.isfinite(data[k]).all()
                and min(data[k]) >= 0
                and np.ptp(data[k][: observed.size]) > 0
            }
            if scales != rms:
                raise ValueError("Readout scales differ from training rollouts")
        normalized = {"H": data[d.LAG]} | {k: data[k] / v for k, v in scales.items()}
        columns = {atom: atom.values(normalized) for atom in atoms}
        offset = data[ctx.offset]
        y = observed - offset[: observed.size].reshape(observed.shape)
        for key, terms in batch.items():
            row = results[key]
            row["attempts"] += 1
            design = np.column_stack(
                [np.ones_like(offset), *(columns[t] for t in terms)]
            )
            try:
                gains = fit_ordered(design, observed, offset, sd, caps, fraction=0.5)
            except (ArithmeticError, np.linalg.LinAlgError):
                row["unresolved"] += 1
                continue
            if np.min(gains[1:]) <= 1e-10 * sd:
                row["inactive"] += 1
                continue
            residual = (design[: observed.size] @ gains).reshape(observed.shape) - y
            losses = np.mean((residual[:, 1:] / sd) ** 2, axis=1)
            nmse = float(losses.mean())
            if row["best"] is None or nmse < row["best"]["nmse"]:
                row["best"] = {
                    "terms": row["terms"],
                    "tau": tau,
                    "nmse": nmse,
                    "per_event": losses.tolist(),
                    "gains": gains.tolist(),
                }
    for key, row in results.items():
        if row["best"] is not None:
            row["spec"], row["best"]["parameters"] = _materialize(
                e, ctx, params, initial, scales, batch[key], row["best"]
            )
    return results
