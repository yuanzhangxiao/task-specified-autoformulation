"""Inspect paired errors and alternate input paths in saved training fits.

This is an offline diagnostic. No ranking, export, or downstream decision reads
the refits. Only a zero-initialized, first-order filter can enter this pilot.
"""

from __future__ import annotations

import argparse
import ast
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.research import paired_levels
from autoformalism.research.structural_span import Family
from scripts import continue_guarded_response as release
from scripts import paired_route_shrink, paired_upstream_probe
from scripts import plot_guarded_effects as saved

PROTOCOL = "paired-levels-1"


def _filter(tree, state, driver):
    """Return the rate parameter for exp(rate) * ((input - 0) - state)."""
    match tree:
        case ast.BinOp(
            ast.Call(ast.Name("exp"), [ast.Name(rate)], []),
            ast.Mult(),
            ast.BinOp(signal, ast.Sub(), ast.Name(z)),
        ) if z == state:
            if (
                isinstance(signal, ast.BinOp)
                and isinstance(signal.op, ast.Sub)
                and isinstance(signal.right, ast.Constant)
                and signal.right.value == 0
            ):
                signal = signal.left
            if isinstance(signal, ast.Name) and signal.id == driver:
                return rate
    return None


def _routes(spec, names, pair, upstream):
    """Check the driver gains, filter initializer and parameter exclusivity."""
    family = Family(spec, names)
    driver, target = pair["driver"], pair["target"]
    direct = release.guards._direct(family, driver, target)
    bypass = release.guards._direct(family, driver, upstream)
    branches = []
    for state, init in family.initial.items():
        if state in names or not isinstance(init, ast.Constant) or init.value != 0:
            continue
        rate = _filter(family.equations[state], state, driver)
        gain = release.guards._direct(family, state, target)
        if gain and rate in family.parameters:
            branches.append((gain, rate))
    if (
        not direct
        or not bypass
        or len(branches) != 1
        or upstream not in spec["graph"]["sources"][target]
    ):
        raise ValueError("Expected a single supported parallel route")
    gain, rate = branches[0]
    if (
        len({gain, rate, direct, bypass}) != 4
        or sum(
            isinstance(n, ast.Name) and n.id == rate
            for tree in (*family.equations.values(), *family.initial.values())
            for n in ast.walk(tree)
        )
        != 1
    ):
        raise ValueError("Shared route parameter")
    return {
        "upstream_gain": bypass,
        "immediate": direct,
        "filtered": gain,
        "log_rate": rate,
    }


def _refit(engine, params, pair, route, start):
    """Matched whole-difference loss and time-constant limits across arms."""
    keys = [route[k] for k in ("immediate", "filtered", "log_rate")]
    i = engine.names.index(pair["target"])
    ix = {r.trajectory_id: j for j, r in enumerate(engine.rows)}
    on, off = ix[pair["on"]], ix[pair["off"]]
    events = [engine.rows[j] for j in (on, off)]
    window = slice(pair["start"], None)
    a, b = [np.asarray(row.targets[pair["target"]]) for row in events]
    records = [engine.records[j] for j in (on, off)]
    t = np.asarray([r.time for r in engine.rows])
    low = -np.log(np.median(t[:, -1] - t[:, 0]))
    high = -np.log(np.max(np.diff(t, axis=1)))
    x0 = np.array([params[k] for k in keys], dtype=float)
    if start:
        x0[:2] = 0
        x0[-1] = (low + high) / 2
    calls = 0

    def unpack(x):
        return params | dict(zip(keys, x.tolist(), strict=True))

    def residual(x):
        nonlocal calls
        calls += 1
        (y, _), (z, _) = engine.model.run(records, engine.vector(unpack(x)))
        return ((y[i] - z[i]) - (a - b))[window]

    result = least_squares(
        residual,
        x0,
        bounds=([-np.inf, -np.inf, low], [np.inf, np.inf, high]),
        x_scale="jac",
        max_nfev=160,
    )
    return unpack(result.x), {
        "success": bool(result.success),
        "status": int(result.status),
        "calls": calls,
        "start": x0.tolist(),
        "terminal": result.x.tolist(),
        "cost": float(result.cost),
        "optimality": float(result.optimality),
    }


def _delta(curves, pair, channel="predicted"):
    a, b = [curves[pair[k]][channel] for k in ("on", "off")]
    return {n: np.subtract(a[n], b[n]).tolist() for n in a}


def _replay(engine, params, pair, before=None):
    result = engine.replay({"parameters": params})
    if not result:
        raise ValueError("Unavailable numerical replay")
    fit, replay = result
    curves = {r["trajectory_id"]: r for r in replay["curves"]}
    if before is not None and any(
        before[k] != curve for k, curve in curves.items() if k != pair["on"]
    ):
        raise ValueError("An unexposed curve changed")
    metrics = {
        "channels": paired_levels.assess(replay["curves"], pair),
        "nmse": replay["nmse"],
        "per_target": replay["per_target"],
        "grid_gap": replay["features"]["grid_gap"],
    }
    return metrics, curves, fit, replay


def _guards(engine, fit, replay, ref, parent):
    trial = release.fit._describe(engine, fit, replay)
    shape = release.response_shape.assess(trial, replay["curves"])
    trial["response_shape"] = shape
    losses = (
        release._losses(ref, trial)
        + release.guards.losses(engine, ref, trial)
        + release.guarded_fit.check(engine, fit["parameters"])["reasons"]
    )
    losses.extend(
        "parent/" + k for k in release.fit_protection.violations(parent, trial)
    )
    return {
        "losses": sorted(set(losses)),
        "response": shape["pairs"][0],
        "exposed_nmse": trial["events"][shape["pairs"][0]["on"]],
    }


def _timing(curves, probe):
    """Compare the first sample attaining the maximum on every training event."""
    target = probe["target"]
    results = {}
    for event, row in curves.items():
        t = row["time"]
        observed = np.asarray(row["observed"][target])
        peak = t[np.argmax(observed)]
        results[event] = {"observed_peak_time": peak}
        for arm in ("baseline", "interpolated", "observed_driver"):
            y = probe[arm][event]
            results[event][arm] = {
                "peak_time_error": t[np.argmax(y)] - peak,
                "rmse": float(np.mean((y - observed) ** 2) ** 0.5),
            }
    return results


def _one(c, train, spec, attempt, parent, upstream, first_grid):
    ref = attempt["report"]
    (pair,) = ref["response_shape"]["pairs"]
    if (
        not pair["mandatory"]
        or not pair["informative"]
        or attempt["violations"]
        or not attempt["terminal_matches"]
    ):
        raise ValueError("Expected an agreed protected fit")
    fit = ref["fit"]
    params = fit["parameters"]
    engine = release.fit._Engine(
        c, spec, train, release.fit.analyze_support(c, spec, train), 100
    )
    engine.set_resolution(fit["rk4_substeps"])
    if [r.trajectory_id for r in engine.rows if np.any(r.inputs[pair["driver"]])] != [
        pair["on"]
    ]:
        raise ValueError("Expected one exposed training trajectory")
    route = _routes(spec, engine.names, pair, upstream)
    stats, curves, checked, _ = _replay(engine, params, pair)
    if checked != fit or stats["nmse"] != ref["nmse"]:
        raise ValueError("Saved fit differs on training replay")
    substitution = paired_upstream_probe.probe(
        spec, fit, train, upstream, pair["target"]
    )
    if any(
        substitution["baseline"][k] != r["predicted"][pair["target"]]
        for k, r in curves.items()
    ):
        raise ValueError("Driver probe reference differs")
    signals = {
        "time": curves[pair["on"]]["time"],
        "observed": _delta(curves, pair, "observed"),
        "protected": _delta(curves, pair),
    }
    result = {
        "pair": pair,
        "route": route,
        "values": {k: params[v] for k, v in route.items()},
        "protected": stats,
        "signals": signals,
        "probe": substitution,
        "timing": _timing(curves, substitution),
        "unchanged_events": len(curves) - 1,
        "refits": {},
    }
    blocked = params | {route["upstream_gain"]: 0.0}
    no_gains = {route["immediate"]: 0.0, route["filtered"]: 0.0}
    for label, point in [
        ("blocked", blocked),
        ("no_gains", params | no_gains),
        ("neither", blocked | no_gains),
    ]:
        result[label], rows, _, _ = _replay(engine, point, pair, curves)
        signals[label] = _delta(rows, pair)
    # JSON sorts phase names alphabetically. Replay the reference so both
    # operands of the sequential phase check use the same chronological order.
    restricted = release._check(engine, spec["formula"]["parameters"])
    if restricted != attempt["reference"]:
        raise ValueError("Restricted reference differs")
    original = release._baseline(parent, c, train, engine.substeps)
    for arm, point in [("kept", params), ("blocked", blocked)]:
        terminals = []
        for start in range(2):
            p, solver = _refit(engine, point, pair, route, start)
            scores, rows, fitted, replay = _replay(engine, p, pair, curves)
            checks = _guards(engine, fitted, replay, restricted, original)
            terminals.append(scores | checks | {"solver": solver})
            if start == 0:
                signals[arm + "_refit"] = _delta(rows, pair)
        result["refits"][arm] = terminals
    p, solver = paired_route_shrink.shrink(
        engine, route, ref, stats, restricted, original
    )
    scores, rows, fitted, replay = _replay(engine, p, pair, curves)
    checks = _guards(engine, fitted, replay, restricted, original)
    for n, cap in solver["change_caps"].items():
        if scores["channels"][n]["change_rmse"] ** 2 > cap:
            checks["losses"].append("difference/" + n)
    if first_grid != engine.substeps:
        engine.set_resolution(first_grid)
        locked = release._check(engine, spec["formula"]["parameters"])
        old = release._baseline(parent, c, train, first_grid)
        _, earlier, _, _ = _replay(engine, params, pair)
        coarse, _, model, rollout = _replay(engine, p, pair, earlier)
        prior = _guards(engine, model, rollout, locked, old)
        checks["losses"].extend("first_grid/" + k for k in prior["losses"])
        checks["first_grid"] = coarse | prior
    result["partial"] = scores | checks | {"solver": solver}
    signals["partial"] = _delta(rows, pair)
    return result


def run(source: Path, joint: Path, effects: Path, out: Path, upstream: str):
    """Verify the prior receipts before reading or creating any checkpoints."""
    panel = release.sealed_read(source)
    parents = release._parents(joint, source, panel["candidates"])
    identities = [
        Path(p).read_text()
        for p in [
            __file__,
            paired_levels.__file__,
            paired_upstream_probe.__file__,
            paired_route_shrink.__file__,
            saved.__file__,
            release.__file__,
            release.fit.__file__,
            release.fit.solver.__file__,
            release.guards.__file__,
            release.fit_protection.__file__,
        ]
    ]
    code = release.content_hash(identities)
    with _lock(out):
        plan = release.sealed_write(
            out / "plan.json",
            {
                "protocol": PROTOCOL,
                "code": code,
                "runtime": _runtime(),
                "source": panel["artifact_sha256"],
                "parents": release.content_hash(parents),
                "effects": release.sealed_read(effects / "summary.json")[
                    "artifact_sha256"
                ],
                "training_only": True,
                "diagnostic_only": True,
                "upstream": upstream,
            },
        )
        results = {}
        for name in saved.CASES:
            c, train, spec = release._load(panel["candidates"][name])
            history = saved._history(effects, plan["source"], name, plan["parents"])
            stage = history[-1]
            if not stage["agreement"]:
                raise ValueError("Expected two-start agreement")
            for attempt in stage["attempts"]:
                label = f"{name}/{attempt['start']}"
                print(label, flush=True)
                key = release.content_hash([plan, c, train, spec, attempt, label])
                results[label] = release.checkpoint(
                    out,
                    label.replace("/", "-"),
                    key,
                    partial(
                        _one,
                        c,
                        train,
                        spec,
                        attempt,
                        parents[name],
                        upstream,
                        history[0]["attempts"][0]["steps"],
                    ),
                )
        return release.sealed_write(
            out / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "training_only": True,
                "diagnostic_only": True,
                "results": results,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "joint", "effects", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    print(run(**vars(parser.parse_args()))["artifact_sha256"])
