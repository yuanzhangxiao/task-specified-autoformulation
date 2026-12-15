"""Generate sparse, positive terminal responses from training graphs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
from math import log

import numpy as np
from scipy.optimize import nnls

from autoformalism.research import discovery_checks as checks
from autoformalism.research.cascade_disposal import solve
from autoformalism.research.feasible_readout import Readout
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.revision_search import MARGIN_SD
from autoformalism.research.staged_fit_search import Search
from autoformalism.research.trajectory_function_fitting import _Rollout

LAG = "responseLag"
RATE = "responseLogRate"
GAINS = [f"responseGain{i}" for i in range(4)]
Term = tuple[str, ...]
Support = tuple[Term, ...]


@dataclass(frozen=True)
class Context:
    """One positive delayed effect with an isolated affine terminal equation."""

    rule: str
    source: str
    target: str
    offset: str
    memory: str
    scale: float
    neighbours: tuple[str, ...]
    old_keys: tuple[str, ...]


def context(e: Search) -> Context:
    """Resolve roles from public requirements, assignments and graph connections."""
    rules = [r for r in e.contract["directions"] if r["kind"] == "delayed_action"]
    if (
        len(rules) != 1
        or rules[0]["expected_sign"] != 1
        or rules[0]["readout"] != "output"
    ):
        raise ValueError("Need one positive delayed output rule")
    rule = rules[0]
    source, target = rule["driver"], rule["target"]
    graph, evidence = e.graph, e.spec["evidence"]
    sources = graph["sources"]
    assigned = [
        a["memory_states"]
        for a in evidence["assignments"]
        if a["requirement_id"] == rule["id"]
    ]
    if len(assigned) != 1 or len(assigned[0]) != 1:
        raise ValueError("Ambiguous memory assignment")
    memory = assigned[0][0]
    offset = evidence["offsets"].get(target)
    rd = Readout(e, target, e.records)
    available = set(rd.public) | set(rd.states)
    if (
        source != rule["source"]
        or graph["initializers"].get(source)
        != {"mode": "observed_initial", "channel": source}
        or evidence["memory_drivers"].get(memory) != source
        or memory not in rd.states
        or not any(memory in s for k, s in sources.items() if k not in (memory, target))
        or not {memory, offset} <= set(sources[target])
        or source in sources[target]
        or any(
            e.contract["target_domains"].get(k) not in ("positive", "nonnegative")
            for k in (source, target)
        )
        or not rule.get("sign_basis")
        or rule.get("identification_limit")
        or not np.isfinite(e.scales[source])
        or e.scales[source] <= 0
        or {LAG, RATE, *GAINS} & (available | set(e.keys) | set(sources))
        or any(offset not in row.auxiliaries for row in e.rows)
        or any(not row.trajectory_id.startswith("train_") for row in e.rows)
        or len(set(rd.lengths)) != 1
        or min(rd.lengths) < 2
    ):
        raise ValueError(
            "Unsupported terminal memory, offset, domain or training panel"
        )
    neighbours = tuple(sorted((available & set(sources[target])) - {offset, memory}))
    if len(neighbours) > 6:
        raise ValueError("Readout enumeration budget exceeded")
    return Context(
        rule["id"],
        source,
        target,
        offset,
        memory,
        e.scales[source],
        neighbours,
        tuple(rd.keys),
    )


def menu(names: tuple[str, ...]) -> list[Support]:
    """All one to three atom supports with a delayed path, plus an implicit bias."""
    atoms = [(LAG,), *((k,) for k in names), *((LAG, k) for k in names)]
    return [
        terms
        for size in range(1, 4)
        for terms in combinations(atoms, size)
        if any(LAG in t for t in terms)
    ]


def _with_lag(parent: dict, ctx: Context, initial: float | None) -> dict:
    """Add a sibling filter without touching the state shared by other equations."""
    if initial is not None and (
        not isinstance(initial, float) or not np.isfinite(initial) or initial < 0
    ):
        raise ValueError("Invalid shared initial")
    spec = deepcopy(parent)
    g, f = spec["graph"], spec["formula"]
    g["variable_types"][LAG] = "differential"
    g["sources"][LAG] = sorted([ctx.source, LAG])
    g["initializers"][LAG] = {
        "mode": "map",
        "public_initials": [ctx.source] if initial is None else [],
        "state_initials": [],
    }
    signal = f"({ctx.source}/{ctx.scale})"
    f["initializers"][LAG] = signal if initial is None else str(initial / ctx.scale)
    f["equations"][LAG] = f"exp({RATE})*({signal}-{LAG})"
    f["parameters"][RATE] = 0.0
    spec["evidence"]["memory_drivers"][LAG] = ctx.source
    return spec


def _check_vector(e: Search, params: dict) -> None:
    """Changing an unsupported coordinate invalidates the frozen comparison."""
    if (
        set(params) != set(e.keys)
        or not np.isfinite(list(params.values())).all()
        or not np.array_equal(e.vector(params)[~e.free], e.start[~e.free])
    ):
        raise ValueError(
            "Expected complete parent vector with fixed parameters preserved"
        )


def _simulations(
    e: Search,
    ctx: Context,
    params: dict,
    extra: list,
    grid: list,
    initial: float | None,
):
    """Integrate once per lag. Use public signals and simulated states."""
    _check_vector(e, params)
    spec = _with_lag(e.spec, ctx, initial)
    flow = _Rollout(spec["graph"], spec["formula"], e.names, 16)
    records = [flow.record(row) for row in e.rows + extra]
    forced = np.concatenate([args[1] for _, args in records], axis=1)
    public = dict(zip(flow.forcings, forced, strict=True))
    for tau in grid:
        point = params | {RATE: -log(tau)}
        values = flow.run(records, np.array([point[k] for k in flow.parameters]))
        states = np.concatenate([v for _, v in values], axis=1)
        signals = public | dict(zip(flow.states, states, strict=True))
        if any(
            not np.isfinite(signals[k]).all() or signals[k].min() < 0
            for k in (ctx.source, LAG, ctx.offset)
        ):
            raise ValueError("Need nonnegative drivers, lags and offsets")
        yield tau, signals


def _columns(data: dict, scales: dict, terms: Support) -> np.ndarray:
    return np.column_stack(
        [
            np.ones_like(data[LAG]),
            *(np.prod([data[k] / scales[k] for k in term], axis=0) for term in terms),
        ]
    )


def groups(rows: list) -> list[list[int]]:
    """Group schedule replicates, allowing a common time translation of all inputs."""
    buckets = {}
    for j, row in enumerate(rows):
        dt = np.diff(row.time)
        if not np.allclose(dt, dt[0]) or dt[0] <= 0:
            raise ValueError("Need regular time grids")
        keys = sorted(row.inputs)
        x = np.array([row.inputs[k] for k in keys])
        nz = np.flatnonzero(np.any(x != 0, axis=0))
        cut = x[:, nz[0] : nz[-1] + 1] if len(nz) else []
        key = (float(dt[0]), tuple(keys), tuple(map(tuple, cut)))
        buckets.setdefault(key, []).append(j)
    return list(buckets.values())


def _key(terms: Support) -> str:
    return "+".join("*".join(term) for term in terms)


def _profile(
    design: np.ndarray,
    y: np.ndarray,
    sd: float,
    offset: np.ndarray,
    terms: Support,
    tau: float,
    folds: list,
    caps: np.ndarray,
    best: list[dict],
    stats: dict,
) -> None:
    """Profile gains without t0. A rejected screen is never an infeasibility claim."""
    n, width = y.shape
    cube = design[: y.size].reshape(n, width, -1)
    a, b = cube[:, 1:], y[:, 1:]
    margin = np.full(len(design), MARGIN_SD * sd)
    margin[y.size :] -= offset[y.size :]
    for ix, train in enumerate(folds):
        try:
            gains, _ = nnls(a[train].reshape(-1, design.shape[1]), b[train].ravel())
        except RuntimeError:
            continue
        key = _key(terms)
        loss = np.mean(((a @ gains - b) / sd) ** 2, axis=1)
        if not np.isfinite(loss).all():
            continue
        if ix == 0 and (max(loss - caps) > 1e-9 or np.min(design @ gains - margin) < 0):
            # A failing unconstrained screen may still admit a much better
            # constrained fit than any of the other lags.
            if key in best[0] and loss.mean() >= best[0][key]["nmse"]:
                continue
            m = design.shape[1]
            stats["retried"] += 1
            c = np.vstack((design, np.eye(m)))
            d = np.r_[margin, np.zeros(m)]
            try:
                gains, _ = solve(a.reshape(-1, m) / sd, b.ravel() / sd, c, d, caps)
            except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
                stats["unresolved"] += 1
                continue
            gains = np.maximum(gains, 0)
            loss = np.mean(((a @ gains - b) / sd) ** 2, axis=1)
            if max(loss - caps) > 2e-8 or min(c @ gains - d) < -1e-8:
                raise ArithmeticError("Lost guarded profile feasibility")
        # Inactive columns are covered by smaller supports.
        if np.min(gains[1:]) <= 1e-10 * sd:
            continue
        score = float(loss[train].mean())
        if key not in best[ix] or score < best[ix][key]["nmse"]:
            best[ix][key] = {
                "terms": [list(t) for t in terms],
                "tau": tau,
                "gains": gains.tolist(),
                "nmse": score,
                "per_event": loss.tolist(),
            }


def choose(tables: list[dict]) -> str | None:
    """Prefer fewer gains within five percent of the best worst-start loss."""
    common = set.intersection(*(set(t) for t in tables))
    if not common:
        return None
    scores = {k: max(t[k]["nmse"] for t in tables) for k in common}
    cutoff = min(scores.values()) * 1.05 + 1e-14
    return min(
        (k for k in common if scores[k] <= cutoff),
        key=lambda k: (len(tables[0][k]["terms"]), scores[k], k),
    )


def screen(
    e: Search,
    params: dict,
    extra: list,
    caps: np.ndarray,
    *,
    initial: float | None = None,
    omit_groups: bool = True,
    ordered: bool = False,
) -> dict:
    """Search a finite grammar on frozen upstream trajectories."""
    ctx = context(e)
    n = len(e.rows)
    if any(not r.trajectory_id.startswith("train_") for r in extra):
        raise ValueError("Only training schedules are permitted")
    if caps.shape != (n,) or not np.isfinite(caps).all() or np.min(caps) < 0:
        raise ValueError("Invalid budgets")
    if initial is not None and (not np.isfinite(initial) or initial < 0 or omit_groups):
        raise ValueError("Shared initial is for full-panel diagnostics only")
    ids = [row.trajectory_id for row in e.rows]
    partitions = groups(e.rows) if omit_groups else []
    if len(partitions) == 1:
        raise ValueError("Need distinct input schedules")
    folds = [np.ones(n, dtype=bool)] + [~np.isin(np.arange(n), g) for g in partitions]
    best = [{} for _ in folds]
    constrained = {}
    stats = {"retried": 0, "unresolved": 0, "order_unresolved": 0}
    times = np.asarray(e.rows[0].time)
    if (
        not np.allclose(np.diff(times), times[1] - times[0])
        or times[1] <= times[0]
        or any(
            not np.allclose(np.asarray(r.time) - r.time[0], times - times[0])
            for r in e.rows
        )
    ):
        raise ValueError("Inconsistent time grids")
    grid = np.geomspace(2 * (times[1] - times[0]), times[-1] - times[0], 25).tolist()
    obs = e.obs[e.names.index(ctx.target)]
    sd = e.scales[ctx.target]
    for i, (tau, data) in enumerate(_simulations(e, ctx, params, extra, grid, initial)):
        if i == 0:
            # RMS changes coefficient units only. There is no gain penalty.
            scales = {
                k: float(np.sqrt(np.mean(data[k][: obs.size] ** 2)))
                for k in ctx.neighbours
                if np.isfinite(data[k]).all()
                and min(data[k]) >= 0
                and np.ptp(data[k][: obs.size]) > 0
            }
            terms = menu(tuple(scales))
            scales[LAG] = 1.0
            y = (obs - data[ctx.offset][: obs.size]).reshape(n, -1)
        for support in terms:
            design = _columns(data, scales, support)
            _profile(
                design, y, sd, data[ctx.offset], support, tau, folds, caps, best, stats
            )
            key = _key(support)
            if ordered:
                from autoformalism.research.initial_order_witness import fit_ordered

                try:
                    gains = fit_ordered(
                        design, obs.reshape(n, -1), data[ctx.offset], sd, caps
                    )
                except (ArithmeticError, np.linalg.LinAlgError):
                    stats["order_unresolved"] += 1
                    continue
                if np.min(gains[1:]) <= 1e-10 * sd:
                    continue
                residual = (design[: obs.size] @ gains).reshape(n, -1) - y
                loss = np.mean((residual[:, 1:] / sd) ** 2, axis=1)
                score = float(loss.mean())
                if key not in constrained or score < constrained[key]["nmse"]:
                    constrained[key] = {
                        "terms": [list(t) for t in support],
                        "tau": tau,
                        "gains": gains.tolist(),
                        "nmse": score,
                        "per_event": loss.tolist(),
                    }
    return {
        "ids": ids,
        "grid": grid,
        "n_supports": len(terms),
        "diagnostics": stats,
        "scales": scales,
        "initial": initial,
        "eligible": best[0],
        "ordered": constrained,
        "folds": [
            {"omitted": [ids[j] for j in g], "profiles": table}
            for g, table in zip(partitions, best[1:], strict=True)
        ],
    }


def materialize(e: Search, params: dict, result: dict, key: str) -> tuple[dict, dict]:
    """Convert a generated support to the restricted graph and transport the fit."""
    ctx = context(e)
    row = result["eligible"][key]
    terms = tuple(tuple(t) for t in row["terms"])
    scales = result["scales"]
    if terms not in menu(ctx.neighbours) or key != _key(terms):
        raise ValueError("Invalid readout support")
    numbers = [row["tau"], *row["gains"], *scales.values()]
    if (
        not np.isfinite(numbers).all()
        or min(row["gains"]) < 0
        or row["tau"] <= 0
        or min(scales.values()) <= 0
        or scales[LAG] != 1
        or len(row["gains"]) != 1 + len(terms)
    ):
        raise ValueError("Invalid readout parameters")
    _check_vector(e, params)
    spec = _with_lag(e.spec, ctx, result["initial"])
    g, f, evidence = spec["graph"], spec["formula"], spec["evidence"]
    point = {k: v for k, v in params.items() if k not in ctx.old_keys}
    point[RATE] = -log(row["tau"])
    point.update(zip(GAINS[: len(terms) + 1], row["gains"], strict=True))
    for k in ctx.old_keys:
        del f["parameters"][k]
    f["parameters"].update({k: v for k, v in point.items() if k not in params})
    pieces = [ctx.offset, f"abs({GAINS[0]})"]
    for j, term in enumerate(terms, 1):
        pieces.append(
            "*".join(
                [
                    f"abs({GAINS[j]})",
                    *(k if k == LAG else f"({k}/{scales[k]})" for k in term),
                ]
            )
        )
    f["equations"][ctx.target] = "+".join(pieces)
    g["sources"][ctx.target] = sorted({ctx.offset}.union(*terms))
    for a in evidence["assignments"]:
        if a["requirement_id"] == ctx.rule:
            a["memory_states"] = [LAG]
    evidence.get("screen_by_target", {}).pop(ctx.target, None)
    return spec, point


def additive_control(
    e: Search, params: dict, extra: list, caps: np.ndarray, grid: list, reference: float
) -> dict:
    """Give the original signed equation the same lag search and all its gains."""
    from autoformalism.research.terminal_diagnostic import diagnose

    ctx = context(e)
    spec = _with_lag(e.spec, ctx, None)
    f = spec["formula"]
    f["parameters"][GAINS[0]] = 0.0
    f["equations"][ctx.target] += f"+abs({GAINS[0]})*{LAG}"
    spec["graph"]["sources"][ctx.target] = sorted(
        [*e.graph["sources"][ctx.target], LAG]
    )
    for a in spec["evidence"]["assignments"]:
        if a["requirement_id"] == ctx.rule:
            a["memory_states"].append(LAG)
    spec["evidence"].get("screen_by_target", {}).pop(ctx.target, None)
    child = build(e, spec)
    child.set_resolution(16)
    profile = []
    for tau in grid:
        trial = diagnose(
            child,
            ctx.target,
            params | {RATE: -log(tau), GAINS[0]: 0.0},
            extra,
            caps,
            reference=reference,
        )
        profile.append(
            {
                "tau": tau,
                "nmse": trial["guarded_nmse"],
                "parameters": trial["guarded_parameters"],
            }
        )
    best = min(
        (r for r in profile if r["nmse"] is not None),
        key=lambda r: r["nmse"],
        default=None,
    )
    return {"profile": profile, "spec": spec, "best": best}


def build(e: Search, spec: dict) -> Search:
    """Recompile with the same public checks as the parent."""
    support = analyze_support(e.contract, spec, e.train)
    if (
        support["missing"]
        or support["missing_inputs"]
        or checks.preflight(e.contract, spec, e.train)["reasons"]
    ):
        raise ValueError("Proposed readout failed graph or support checks")
    return Search(e.contract, spec, e.train, support, 100)


def initial_diagnostic(e: Search, params: dict, target: str, curves: list) -> dict:
    """Test all recorded initial orders, holding the fitted initialization fixed."""
    from autoformalism.research.initial_order_witness import assess

    if [r.trajectory_id for r in e.rows] != [r["trajectory_id"] for r in curves]:
        raise ValueError("Unmatched order replay")
    values = e.model.run(e.records, e.vector(params))
    rd = Readout(e, target, e.records)
    offset, basis = rd._design(values)
    if len(rd.positive) != len(rd.keys):
        raise ValueError("Requires magnitude gains")
    ix = np.cumsum([0, *rd.lengths[:-1]])
    observed = rd.obs[ix]
    predicted = np.array([row["predicted"][target][0] for row in curves])
    if not np.allclose(
        predicted,
        offset[ix] + basis[ix] @ np.abs([params[k] for k in rd.keys]),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError("Readout and initial replay disagree")
    return assess(
        [r.trajectory_id for r in e.rows], observed, offset[ix], basis[ix], predicted
    ) | {
        "max_absolute_error": float(np.max(np.abs(predicted - observed))),
        "predicted": predicted.tolist(),
        "observed": observed.tolist(),
    }
