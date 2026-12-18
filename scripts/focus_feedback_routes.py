"""A small fallback search on coefficients that vanish without the rare input.

This search uses just the exposed rollout. Any proposed point must subsequently
pass the complete independent audit on every training schedule. Relaxations
localize tradeoffs and can never authorize an equation edit or a new forecast.
"""

from __future__ import annotations

import ast
from collections import Counter

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import fit_protection, intervention_guards
from autoformalism.research.feature_refit import _square
from autoformalism.research.structural_span import Family
from scripts import audit_paired_levels, refit_feedback


def coordinates(engine, focus: dict) -> dict:
    """Find exclusive gains on this input and on zero-initialized linear filters."""
    driver = focus["driver"]
    if any(
        any(r.inputs[driver]) for r in engine.rows if r.trajectory_id != focus["on"]
    ):
        return {}
    fam = Family(engine.spec, engine.names)
    free = {n for n, ok in zip(engine.keys, engine.free, strict=True) if ok}
    counts = Counter(
        n.id
        for tree in (*fam.equations.values(), *fam.initial.values())
        for n in ast.walk(tree)
        if isinstance(n, ast.Name)
    )
    keys = {}
    for name in sorted(fam.rules):
        gain = intervention_guards._direct(fam, driver, name)
        if gain in free:
            keys[gain] = "direct"
    for state, init in sorted(fam.initial.items()):
        if (
            state in engine.names
            or not isinstance(init, ast.Constant)
            or init.value != 0
        ):
            continue
        rate = audit_paired_levels._filter(fam.equations[state], state, driver)
        if not rate:
            continue
        if rate in free and counts[rate] == 1:
            keys[rate] = "log_rate"
        for name in sorted(fam.rules):
            gain = intervention_guards._direct(fam, state, name)
            if gain in free:
                keys[gain] = "filtered"
    return keys


def groups(names):
    return ("levels", *("pair/" + k for k in names))


def group(label: str) -> str:
    parts = label.split("/")
    return "levels" if len(parts) == 3 else "pair/" + parts[-2]


def protect(arm: str, key: str) -> bool:
    """Apply one group alone or leave just that group out in an ablation."""
    return (
        arm == "strict"
        or arm == "only_" + group(key)
        or (arm.startswith("except_") and arm != "except_" + group(key))
    )


def arms(names):
    return (
        "strict",
        "prior",
        *(prefix + g for g in groups(names) for prefix in ("only_", "except_")),
    )


def _losses(search, errors, arm, i):
    """Intersection of prior phase caps and level budgets plus optional locks."""
    slack = []
    limits = search.limits
    event = np.array(
        [[_square(row[s][1:])[0] for s in limits.events.values()] for row in errors]
    )
    values = np.r_[event.ravel(), event.mean(axis=1), event.mean()]
    # Omit immutable constraints from the local Jacobian. Tiny roundoff at
    # an unchanged event can otherwise make the local SQP appear infeasible.
    gaps = 1 - values / search.caps
    slack.extend(gaps[i : event.size : event.shape[1]])
    slack.extend(gaps[event.size :])
    slack.append(1 - event[:, i].mean() / search.budgets[i])
    for j, on, off, region, cap in search.blocks:
        slack.append(1 - _square((errors[j, on] - errors[j, off])[region])[0] / cap)
    if arm != "prior":
        for name, value in limits.losses(errors).items():
            if not protect(arm, name):
                continue
            if (
                group(name) == "levels"
                and name.split("/")[1] != search.e.rows[i].trajectory_id
            ):
                continue
            base = limits.base[name]
            slack.append(
                (base + fit_protection.ROUND_OFF / 2 - value[0]) / max(base, 1e-8)
            )
    return np.array(slack)


def solve(packet: dict, evidence: dict, arm: str, start: str, budget: int) -> dict:
    """Refit a graph-derived block with a small dense constrained optimizer."""
    e = refit_feedback.engine_for(packet)
    focus = evidence["selection"]
    keys = coordinates(e, focus)
    if not keys or start not in ("locked", "reduced") or arm not in arms(e.names):
        raise ValueError("Unsupported local search")
    search = refit_feedback.WindowSearch(e, packet, evidence, budget, "strict")
    limits = search.limits
    on = focus["on"]
    region = limits.events[on]
    i = list(limits.events).index(on)
    initial = packet["fit"]["parameters"]
    units = np.array(
        [
            1.0 if tag == "log_rate" else max(abs(initial[k]), 1.0)
            for k, tag in keys.items()
        ]
    )
    x0 = np.array([initial[k] for k in keys]) / units
    # Only perturb gains, keeping the time constants of all memories intact.
    other = np.array(
        [
            x if tag == "log_rate" else x * 0.5
            for x, tag in zip(x0, keys.values(), strict=True)
        ]
    )
    indices = [search.names.index(k) for k in keys]
    lo = x0 + search.lo[indices] * search.units[indices] / units
    hi = x0 + search.hi[indices] * search.units[indices] / units
    x = x0 if start == "locked" else np.clip(other, lo, hi)
    # The locked reference is scored on the finer grid. Recreate the
    # search-grid residuals for the invariant rows before splicing the trial.
    errors = search.evaluate(np.zeros(len(search.names)))[0]
    cache = {}
    best = None
    calls = 0

    def unpack(z):
        return initial | dict(zip(keys, (units * z).tolist(), strict=True))

    def score(z):
        nonlocal calls, best
        if np.array_equal(cache.get("point"), z):
            return cache["score"]
        if calls >= budget:
            raise TimeoutError
        calls += 1
        [(y, _)] = e.model.run([e.records[i]], e.vector(unpack(z)))
        errors[:, region, 0] = (y - e.obs[:, region]) / e.scale[:, None]
        loss = float(_square(limits.objective(errors))[0])
        slack = np.r_[
            _losses(search, errors, arm, i),
            np.min((y - search.floors[i]) / e.scale[:, None], axis=1),
        ]
        if not np.isfinite(loss) or not np.all(np.isfinite(slack)):
            raise ArithmeticError
        if min(slack) >= -1e-8 and (best is None or loss < best[0]):
            best = loss, unpack(z)
        cache.update(point=z.copy(), score=(loss, slack))
        return loss, slack

    good = False
    terminal = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            score(x0)
            sol = minimize(
                lambda z: score(z)[0],
                x,
                method="SLSQP",
                bounds=list(zip(lo, hi, strict=True)),
                constraints={"type": "ineq", "fun": lambda z: score(z)[1]},
                options={"ftol": 1e-10, "maxiter": budget, "eps": 1e-7},
            )
            loss, slack = score(sol.x)
            terminal = unpack(sol.x)
            good = bool(sol.success)
            stop = str(sol.message)
            if (
                good
                and min(slack) >= -1e-8
                and (best is None or loss <= best[0] + 1e-9)
            ):
                best = loss, terminal
    except (ArithmeticError, RuntimeError, TimeoutError, np.linalg.LinAlgError) as exc:
        stop = "budget" if isinstance(exc, TimeoutError) else "numerical_failure"
    value, params = best or (None, None)
    return {
        "arm": arm,
        "start": start,
        "initial": unpack(x),
        "budget": budget,
        "steps": e.substeps,
        "free": len(keys),
        "coordinates": keys,
        "shot": {
            "stop": stop,
            "calls": calls,
            "parameters": params,
            "success": good,
            "terminal": terminal,
            "feature_mse": value,
            "terminal_matches": good and params == terminal,
        },
    }
