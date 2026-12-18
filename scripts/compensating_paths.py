"""Find and refit parallel input paths using only fitted training events."""

from __future__ import annotations

from collections import defaultdict
from contextlib import suppress
from copy import deepcopy

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import (
    fit_protection,
    integrated_roster,
    intervention_guards,
    paired_levels,
    response_shape,
)
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.research.structural_span import Family
from autoformalism.research.training_route_refit import PER_TARGET
from scripts import audit_paired_levels as audit
from scripts import paired_route_shrink as shrink

EPS = fit_protection.ROUND_OFF
POLICY = {
    "protocol": "paired-output-revision-1",
    "probe_fractions": [0.5, 0.0],
    "starts": 2,
    "calls_per_start": 500,
    "maximum_nominations": 1,
    "arms": ["focal", "joint", "protected", "shared_filter"],
    "extension": "one existing input filter into one affected terminal readout",
    "objective": "mean paired MSE in training SD across outputs",
    "protection": "levels, phases, conditional effects and output differences",
    "agreement_factor": 1.05,
    "roundoff": EPS,
    "training_only": True,
}


def loss(channels: dict, scales: dict) -> float:
    """Compare outputs in training units, even for tiny observed differences."""
    return float(
        np.mean([(v["change_rmse"] / scales[k]) ** 2 for k, v in channels.items()])
    )


def compensation(
    before: dict, after: dict, scales: dict, focus: str, other: str
) -> dict:
    """Require opposing changes in the two losses, beyond solver roundoff."""

    def improvement(k):
        return (before[k]["change_rmse"] ** 2 - after[k]["change_rmse"] ** 2) / scales[
            k
        ] ** 2

    benefit, damage = improvement(other), -improvement(focus)
    return {
        "improvement": benefit,
        "cost": damage,
        "opposed": min(benefit, damage) > EPS,
    }


def _coordinates(engine, pair, other):
    """Recognize two exclusive direct gains, optionally with a dedicated filter."""
    f = Family(engine.spec, engine.names)
    driver, target = pair["driver"], pair["target"]
    keys = {
        "upstream_gain": intervention_guards._direct(f, driver, other),
        "immediate": intervention_guards._direct(f, driver, target),
    }
    if not all(keys.values()):
        return None
    with suppress(ValueError):
        # Use a filter only if its exact identity and ownership are verified.
        keys = audit._routes(engine.spec, engine.names, pair, other)
    if not all(engine.free[engine.keys.index(k)] for k in keys.values()):
        return None
    return keys


def _probe(engine, params: dict, pair: dict, baseline, other, key) -> list:
    records = []
    for fraction in POLICY["probe_fractions"]:
        point = params | {key: params[key] * fraction}
        replay = engine.replay({"parameters": point})
        if not replay:
            records.append(
                {"fraction": fraction, "opposed": False, "reason": "unverified replay"}
            )
            continue
        scores = paired_levels.assess(replay[1]["curves"], pair)
        contrast = compensation(baseline, scores, engine.scales, pair["target"], other)
        records.append({"fraction": fraction, "channels": scores, **contrast})
    return records


def identify(engine, ref: dict, curves: list) -> dict:
    """Search verified comparisons and measured ancestors without named channels."""
    params = ref["fit"]["parameters"]
    candidates, diagnostics = [], []
    repeated = defaultdict(set)
    for point in ref["points"]:
        if abs(point["error"]) > point["floor"]:
            key = point["target"], point["kind"], point["error"] > 0
            repeated[key].add(point["trajectory_id"])
    warnings = [
        {"target": name, "feature": kind, "predicted_high": high, "events": sorted(ids)}
        for (name, kind, high), ids in sorted(repeated.items())
        if len(ids) >= 2
    ]
    for pair in ref["response_shape"]["pairs"]:
        if not pair["informative"] or not pair["adequate"] or not pair["mandatory"]:
            continue
        driver, target = pair["driver"], pair["target"]
        channels = paired_levels.assess(curves, pair)
        record = {"pair": pair, "channels": channels, "probes": {}}
        diagnostics.append(record)
        active = [r.trajectory_id for r in engine.rows if any(r.inputs[driver])]
        if active != [pair["on"]] or any(r.inputs[driver][0] for r in engine.rows):
            record["reason"] = "requires a single exposure from zero"
            continue
        ancestors = _ancestors(target, ref["fit"]["effective_sources"])[0]
        for other in sorted(ancestors.intersection(engine.names) - {target}):
            keys = _coordinates(engine, pair, other)
            if not keys or not params[keys["upstream_gain"]]:
                record["probes"][other] = {"reason": "no isolated parallel gains"}
                continue
            trials = _probe(
                engine, params, pair, channels, other, keys["upstream_gain"]
            )
            record["probes"][other] = {"route": keys, "trials": trials}
            for p in trials:
                if p["opposed"]:
                    candidates.append(
                        {
                            "index": len(diagnostics) - 1,
                            "other": other,
                            "route": keys,
                            "fraction": p["fraction"],
                            "improvement": p["improvement"],
                            "cost": p["cost"],
                        }
                    )
    pick = min(
        candidates,
        key=lambda p: (-p["improvement"], p["cost"], p["index"], p["other"]),
        default=None,
    )
    return {"diagnostics": diagnostics, "nomination": pick, "repeated": warnings}


def limits(refs: list, pair: dict, channels: dict, engine) -> tuple:
    """Intersect the current and inherited allowances, keeping the focal peak."""
    on = pair["on"]
    events = [fit_protection.limits(r)["events"][on] for r in refs]
    caps = {n: min(row[n] for row in events) + EPS for n in engine.names}
    phases = {}
    identity = ("driver", "on", "off", "target", "start")
    for r in refs:
        # The unrepaired ancestor need not have a successful paired response.
        for p in r.get("response_shape", {}).get("pairs", []):
            if any(p[k] != pair[k] for k in identity) or not p["adequate"]:
                continue
            for k, v in p["phase_errors"].items():
                phases[k] = min(
                    phases.get(k, np.inf), PER_TARGET * v["rmse"] ** 2 + EPS
                )
    phases["peak"] = min(
        phases["peak"], pair["phase_errors"]["peak"]["rmse"] ** 2 + EPS
    )
    change = shrink.change_caps({"channels": channels}, engine.scales)
    return phases, caps, change


def peak_bounds(channels: dict, scales: dict) -> dict:
    """Protect absolute errors at the observed focal peak, even for tiny signals."""
    return {
        name: float(
            np.hypot(
                row["observed_at_focal_peak"] - row["predicted_at_focal_peak"],
                np.sqrt(EPS) * scales[name],
            )
        )
        for name, row in channels.items()
    }


def collateral(before: dict, after: dict, scales: dict) -> list[str]:
    """Find outputs losing accuracy at the peak or across the whole response."""
    peaks = peak_bounds(before, scales)
    return [
        k
        for k in sorted(before)
        if abs(after[k]["observed_at_focal_peak"] - after[k]["predicted_at_focal_peak"])
        > peaks[k]
        or after[k]["change_rmse"] ** 2
        > before[k]["change_rmse"] ** 2 + EPS * scales[k] ** 2
    ]


def extend(engine, evidence: dict, damaged: list[str]) -> tuple | None:
    """Share a zero-initialized filter only with a terminal affected readout."""
    pick = evidence["nomination"]
    pair = evidence["diagnostics"][pick["index"]]["pair"]
    rate = pick["route"].get("log_rate")
    if not rate:
        return None
    family = Family(engine.spec, engine.names)
    states = [
        n
        for n in family.initial
        if audit._filter(family.equations[n], n, pair["driver"]) == rate
    ]
    if len(states) != 1:
        return None
    state = states[0]
    spec = deepcopy(engine.spec)
    edges = spec["graph"]["sources"]
    outputs = [
        k
        for k in damaged
        if k in family.algebraic
        and state not in edges[k]
        and not any(k in v for v in edges.values())
        and pick["other"] in _ancestors(k, edges)[0]
    ]
    if len(outputs) != 1:
        return None
    name = outputs[0]
    key = "sharedResponseGain"
    while key in engine.keys or key in edges or any(key in v for v in edges.values()):
        key += "x"
    edges[name] = sorted([*edges[name], state])
    formula = spec["formula"]
    formula["equations"][name] = f"({formula['equations'][name]})+{key}*{state}"
    formula["parameters"][key] = 0.0
    if integrated_roster.forbidden_uses(engine.contract, spec):
        return None
    return spec, {"state": state, "output": name, "key": key}


def solve(
    engine,
    refs: list,
    evidence: dict,
    joint: bool,
    start: int,
    *,
    protect_all: bool = False,
    extension: dict | None = None,
) -> dict:
    """Minimize the same joint difference loss with and without the extra gain."""
    pick = evidence["nomination"]
    record = evidence["diagnostics"][pick["index"]]
    pair, route = record["pair"], pick["route"]
    params = refs[0]["fit"]["parameters"]
    names = ["immediate"] + (["filtered", "log_rate"] if "filtered" in route else [])
    if extension:
        route = route | {"readout": extension["key"]}
        params = params | {extension["key"]: 0.0}
        names.append("readout")
    if joint:
        names.append("upstream_gain")
    keys = [route[k] for k in names]
    chosen = [
        next(i for i, r in enumerate(engine.rows) if r.trajectory_id == pair[k])
        for k in ("on", "off")
    ]
    records = [engine.records[i] for i in chosen]
    actual, control = [
        np.array([engine.rows[i].targets[n] for n in engine.names]) for i in chosen
    ]
    j = engine.names.index(pair["target"])
    w = slice(pair["start"], None)
    signal = (actual - control)[:, w]
    height = np.max(abs(signal[j]))
    regions = response_shape._phases(signal[j])
    phases, events, changes = limits(refs, pair, record["channels"], engine)
    peak = int(np.argmax(abs(signal[j])))
    extra = []
    if protect_all:
        peaks = peak_bounds(record["channels"], engine.scales)
        extra = [peaks[n] for n in engine.names]
        changes = {
            n: record["channels"][n]["change_rmse"] ** 2 + EPS * engine.scales[n] ** 2
            for n in engine.names
        }
    caps = np.array(
        [
            *[phases[k] for k in regions],
            *[events[n] for n in engine.names],
            *[changes[n] for n in engine.names],
        ]
    )
    origin = np.array([params[k] for k in keys])
    units = np.maximum(abs(origin), 1.0)
    bounds = [(None, None) for _ in names]
    if "log_rate" in names:
        i = names.index("log_rate")
        units[i] = 1.0
        spans = [r.time[-1] - r.time[0] for r in engine.rows]
        longest = max(max(np.diff(r.time)) for r in engine.rows)
        bounds[i] = (-np.log(np.median(spans)), -np.log(longest))
        if not bounds[i][0] <= origin[i] <= bounds[i][1]:
            return {
                "success": False,
                "calls": 0,
                "reason": "reference rate outside search interval",
            }
    if joint:
        units[-1] = origin[-1]
        bounds[-1] = (0.0, 1.0)
    x0 = origin / units
    if start:
        x0[0] *= 0.95
        if joint:
            x0[-1] = 0.5
        if np.array_equal(x0, origin / units):
            x0[0] += 0.05
    cache = {}

    def point(x):
        return params | dict(zip(keys, (x * units).tolist(), strict=True))

    def evaluate(x):
        key = tuple(x)
        if key not in cache:
            if len(cache) >= POLICY["calls_per_start"]:
                raise TimeoutError
            (y, _), (z, _) = engine.model.run(records, engine.vector(point(x)))
            err = (y - z)[:, w] - signal
            phase = [
                np.mean((err[j, region] / height) ** 2) for region in regions.values()
            ]
            event = np.mean(((y - actual)[:, 1:] / engine.scale[:, None]) ** 2, axis=1)
            diff = np.mean(err**2, axis=1)
            rel = np.concatenate([phase, event, diff]) / caps
            if protect_all:
                # Linear inequalities preserve the sign-independent error band.
                ratio = err[:, peak] / extra
                rel = np.concatenate([rel, ratio, -ratio])
            if not np.isfinite(rel).all():
                raise ArithmeticError
            cache[key] = float(np.mean(diff / engine.scale**2)), rel
        return cache[key]

    scale = max(loss(record["channels"], engine.scales), EPS)
    info = {"initial": point(x0), "keys": keys}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            # Do not make a fixed coordinate infeasible by demanding a reserve
            # greater than its original slack. Final replay uses the exact caps.
            slack = 1 - evaluate(origin / units)[1]
            reserve = np.clip(slack / 2, 0, shrink.SEARCH_RESERVE)
            solved = minimize(
                lambda x: evaluate(x)[0] / scale,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints={
                    "type": "ineq",
                    "fun": lambda x: 1 - reserve - evaluate(x)[1],
                },
                options={"ftol": 1e-9, "maxiter": 100},
            )
            ok = bool(solved.success and np.all(evaluate(solved.x)[1] <= 1))
    except (ArithmeticError, TimeoutError) as err:
        return info | {
            "success": False,
            "reason": type(err).__name__,
            "calls": len(cache),
        }
    return info | {
        "success": ok,
        "calls": len(cache),
        "reason": str(solved.message),
        "parameters": point(solved.x) if ok else None,
    }
