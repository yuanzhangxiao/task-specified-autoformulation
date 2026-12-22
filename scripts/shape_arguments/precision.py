"""Numerical sensitivity of frozen equations, without retries or selection changes."""

from __future__ import annotations

import argparse
import json
import operator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import mpmath
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import formula, verify

from . import audit, metrics, policies

LIMIT = 0.01


def _function(node: formula.Node, context, bindings: dict):
    """Build an independent high precision reader from a previously checked tree."""
    if node.value is not None:
        return lambda x, y: context.mpf(node.value)
    if not node.args:
        if node.op == "X":
            return lambda x, y: x
        if node.op == "Y":
            return lambda x, y: y
        constant = context.mpf(bindings[node.op])
        return lambda x, y: constant
    ops = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "neg": operator.neg,
        "pow": context.power,
        "abs": abs,
        "sin": context.sin,
        "cos": context.cos,
        "tanh": context.tanh,
        "exp": context.exp,
        "expm1": context.expm1,
        "log": context.log,
        "log1p": context.log1p,
        "sqrt": context.sqrt,
        "atan": context.atan,
        "asinh": context.asinh,
    }
    if node.op not in ops:
        raise ValueError("High precision cross-check needs another operation")
    op = ops[node.op]
    funcs = [_function(c, context, bindings) for c in node.args]
    return lambda x, y: op(*(g(x, y) for g in funcs))


def forcing(model: dict):
    """Evaluate the full forcing at 50 digits before going back to double."""
    context = mpmath.mp.clone()
    context.dps = 50
    num = context.mpf
    beta = [num(x) for x in model["beta"]]
    terms = []
    for gain, term in zip(beta[3:], model["terms"], strict=True):
        phi = formula.compile_form(term["family"])
        bindings = dict(zip(phi.parameters, term["theta"], strict=True))
        f = _function(phi.tree, context, bindings)
        sx, sy = map(num, term["scales"])
        a, b = term["arguments"]
        terms.append((gain, f, sx, sy, a, b, num(term.get("center", 0.0))))

    def rate(u, v):
        u, v = num(float(u)), num(float(v))
        xy = {"u": context.tanh(u), "v": context.tanh(v)}
        total = beta[0] + beta[1] * u + beta[2] * v
        for g, f, sx, sy, a, b, center in terms:
            total += g * (f(sx * xy[a], sy * xy[b]) - center)
        return float(total)

    return rate


def refined(raw: dict, model: dict, steps: int = 8) -> np.ndarray:
    """High precision forcing followed by a separate double precision RK4 replay."""
    t = raw["time"]
    dt = np.diff(t)
    if not np.allclose(dt, dt[0]) or dt[0] <= 0 or steps < 1:
        raise ValueError("Constant positive time spacing required")
    h = dt[0] / steps
    knots = np.linspace(t[0], t[-1], len(dt) * steps * 2 + 1)
    value = forcing(model)
    curves = []
    for u, v, initial in zip(raw["u"], raw["v"], raw["observed"][:, 0], strict=True):
        z = list(map(value, np.interp(knots, t, u), np.interp(knots, t, v)))
        out = [initial]
        y = initial
        for k in range(0, len(z) - 1, 2):
            p = z[k] - 0.45 * y
            q = z[k + 1] - 0.45 * (y + h * p / 2)
            r = z[k + 1] - 0.45 * (y + h * q / 2)
            s = z[k + 2] - 0.45 * (y + h * r)
            y += (h / 6) * (p + 2 * (q + r) + s)
            if (k + 2) % (2 * steps) == 0:
                out.append(y)
        curves.append(out)
    return np.array(curves)


def check(raw: dict, item: dict, links: dict) -> dict:
    obs = raw["observed"]
    sd = item["scale"]
    seen = {}
    result = {}
    for j, row in item["draws"].items():
        result[j] = {}
        for m, model in row["models"].items():
            score = row["scores"][m]
            if score["status"] != "ok":
                result[j][m] = {"status": score["status"]}
                continue
            key = links[j][m]
            pred = raw[key]
            np.testing.assert_array_equal(pred[:, 0], obs[:, 0])
            losses = np.mean(np.square((pred[:, 1:] - obs[:, 1:]) / sd), axis=1)
            np.testing.assert_allclose(losses, score["events"], atol=2e-12, rtol=1e-8)
            if key not in seen:
                rk = verify.rk4(raw["time"], raw["u"], raw["v"], obs[:, 0], model)
                error = float(np.max(np.abs(rk - pred)) / sd)
                sensitive = max(error, score["max_grid_delta"]) >= LIMIT
                precision = refined(raw, model) if sensitive else rk
                if not np.isfinite([rk, precision]).all():
                    raise ArithmeticError("Failed independent solver")
                seen[key] = {
                    "status": "ok",
                    "sha256": content_hash(model),
                    "nmse32": score["nmse"],
                    "nmse64": score["refined_nmse"],
                    "delta64": score["max_grid_delta"],
                    "sensitive": sensitive,
                    "delta_rk4": error,
                    "independent": float(
                        np.mean(np.square((precision[:, 1:] - obs[:, 1:]) / sd))
                    ),
                    "rk4": float(np.mean(np.square((rk[:, 1:] - obs[:, 1:]) / sd))),
                }
            if seen[key]["sha256"] != content_hash(model):
                raise ValueError("Reused an unrelated forecast")
            result[j][m] = seen[key]
    return result


def _job(task: tuple) -> tuple[str, dict]:
    root, index, pin, name, entry = task

    def work():
        links, raw = audit.read_case(root / "replay", index, name)
        return check(raw, audit.case_data(entry), links)

    result = locks.stage(root / "precision", name, content_hash([pin, name]), work)
    return name, result


def summarize(rows: dict) -> dict:
    table = {}
    for m in metrics.METHODS:
        keys = policies.NULLS if m == metrics.SHUFFLED else (m,)
        observations = [
            (k, j, key, r[key])
            for k, case in rows.items()
            for j, r in case.items()
            for key in keys
        ]
        finite = [v for *_, v in observations if v["status"] == "ok"]
        table[m] = {
            "failed": len(observations) - len(finite),
            "max_grid_delta": max((v["delta64"] for v in finite), default=None),
            "max_rk4_delta": max((v["delta_rk4"] for v in finite), default=None),
            "sensitive": [
                [k, j, p] for k, j, p, v in observations if v.get("sensitive")
            ],
            **{
                f: fmean(v[f] for v in finite)
                if len(finite) == len(observations)
                else None
                for f in ("nmse32", "nmse64", "rk4", "independent")
            },
        }
    return table


def run(root: Path, workers: int) -> dict:
    _, rows, ref = audit.setup(root)
    index = sealed_read(root / "replay" / "index.json")
    if index["plan"] != ref or set(index["items"]) != set(rows):
        raise ValueError("Stale or missing replay controls")
    folder = root / "precision"
    with _lock(folder):
        pin = locks.pin(
            folder,
            {"curves": index["artifact_sha256"]},
            {
                "code": content_hash(
                    [Path(p).read_text() for p in (__file__, verify.__file__)]
                )
            },
        )
        tasks = [(root, index, pin, k, r) for k, r in rows.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(pool.map(_job, tasks))
        return sealed_write(
            folder / "scores.json",
            {"plan": pin, "value": summarize(results), "cases": results},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.workers)["value"], indent=2))
