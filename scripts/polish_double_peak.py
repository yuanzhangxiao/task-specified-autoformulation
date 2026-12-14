"""Local constrained continuation after the two-peak least-squares screen."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.research.feature_refit import _derivative, _square
from autoformalism.research.revision_feasibility import removals
from scripts import run_double_peak as f

LIMIT = 160


def local_features(meals, error, sd):
    """Measure the decline and the turn on both sides in physical units."""
    terms = []
    for meal in meals:
        pair = f.dp.pair(meal.measured)
        i, j, k = pair["minutes"]
        r = sd * error[meal.section]
        # Dose-normalized loss, with a floor for very shallow measured dips.
        w = sum(m.group == meal.group for m in meals) ** -0.5
        terms.append(0.09 * w * (r[i] - r[j]) / max(0.5, pair["dip"]))
        for n in (i, j, k):
            terms.append(0.04 * w * (r[n + 3] - r[n - 3]) / max(0.5, pair["dip"]))
    return np.stack(terms)


def oracle(case):
    """Retain the fine reference budgets but search at two RK4 steps per minute."""
    m = f.setup(case)
    search = f.parent.pilot.original.source.runner.search
    obj = search.prepare(*case[0], search.SETTINGS["seed"])
    e = m.e
    e.set_resolution(2)
    m.records = e.records + [e.model.record(row) for row in removals(obj)]
    m.derivatives = {
        args[-1].size + 1: _derivative(flow, e.model.ca) for flow, args in m.records
    }
    m.timed = True
    return m


def polish(case, family, point):
    """Use all parameters, imposing the original protections as inequalities."""
    m = oracle(case)
    _, low, high, rate, gains = f.controls(m, family, f.STARTS[0], point)
    x = m.e.vector(point)
    x[gains] /= np.exp(x[rate]) / np.sqrt(300.0)

    def physical(u):
        p = u.copy()
        p[gains] *= np.exp(p[rate]) / np.sqrt(300.0)
        return p

    def matrix(u, jac):
        p = physical(u)
        err, feat, a = m.evaluate(m.encode(p), jac)
        landmarks = local_features(m.meals, err[m.channel], m.e.scale[m.channel])
        terms = np.vstack([feat, landmarks])
        a[0] = len(terms) * _square(terms) + _square(err)
        if jac:
            g = a[:, 1:] / m.units
            g[:, rate] += g[:, gains] @ p[gains]
            g[:, gains] *= np.exp(p[rate]) / np.sqrt(300.0)
            a[:, 1:] = g
        return a

    initial = matrix(x, True)
    # Keep the model's original coefficient domains. Use fixed column scaling
    # at each start, computed from both the objective and its active guards.
    unit = np.maximum(np.abs(x), 0.2)
    scale = np.maximum(1 / unit, np.minimum(100.0, np.max(abs(initial[:, 1:]), axis=0)))
    best, saved, cache = np.inf, None, {}

    def evaluate(w, jac=False):
        nonlocal best, saved
        if (not np.array_equal(w, cache.get("w"))) or (
            jac and cache["a"].shape[1] == 1
        ):
            try:
                with np.errstate(invalid="raise", over="raise", divide="raise"):
                    a = matrix(x + w / scale, jac)
            except ArithmeticError:
                if jac:
                    raise
                a = np.full((len(initial), 1), -1e6)
                a[0, 0] = 1e6
            cache.update(w=w.copy(), a=a)
            if a[0, 0] < best and min(a[1:, 0]) >= -1e-8:
                best, saved = float(a[0, 0]), w.copy()
        return cache["a"]

    result = minimize(
        lambda w: evaluate(w)[0, 0],
        np.zeros_like(x),
        jac=lambda w: evaluate(w, True)[0, 1:] / scale,
        method="SLSQP",
        constraints={
            "type": "ineq",
            "fun": lambda w: evaluate(w)[1:, 0],
            "jac": lambda w: evaluate(w, True)[1:, 1:] / scale,
        },
        bounds=list(zip((low - x) * scale, (high - x) * scale, strict=True)),
        options={"maxiter": LIMIT, "ftol": 1e-8},
    )
    terminal = evaluate(result.x)
    slack = float(min(terminal[1:, 0]))

    def pars(w):
        return dict(zip(m.names, physical(x + w / scale).tolist(), strict=True))

    matches = bool(result.success and slack >= -1e-8 and terminal[0, 0] <= best + 1e-8)
    return {
        "stop": str(result.message),
        "success": matches,
        "optimizer_success": bool(result.success),
        "calls": m.calls,
        "jacobians": m.jacobians,
        "iterations": result.nit,
        "parameters": pars(result.x if matches or saved is None else saved),
        "terminal": pars(result.x),
        "feasible_saved": saved is not None,
        "min_slack": slack,
        "cost": float(terminal[0, 0]),
    }


def _job(args):
    root, plan, case, label, fit = args
    family = label.split("-")[0]
    record = f.checkpoint(
        root / "continuations",
        label,
        f.content_hash([plan, label]),
        partial(polish, f.dp.edit(case, family), family, fit["parameters"]),
    )
    print(label, record["stop"], record["min_slack"], record["cost"], flush=True)
    return label, record


def run(root: Path, workers: int):
    results = f.run(root, workers)
    case, _ = f.intake()
    with f._lock(root):
        plan = f.sealed_write(
            root / "polish-plan.json",
            {
                "upstream": results["artifact_sha256"],
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "limit": LIMIT,
            },
        )
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(
                pool.map(
                    _job,
                    [
                        (root, plan, case, k, v)
                        for k, v in sorted(results["fits"].items(), reverse=True)
                    ],
                )
            )
        return f.sealed_write(
            root / "polished.json", {"plan": plan["artifact_sha256"], "fits": fits}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=f.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
