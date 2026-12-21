"""Repeat the forecast calculation with NumPy and independent quadrature."""

from __future__ import annotations

import argparse
import ast
import operator
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import expit

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import assess, panel, study

METHODS = ("wide", "deterministic", "20b", "combined", "deterministic_time")
UNARY = {"tanh": np.tanh, "sigmoid": expit, "exp": np.exp, "sin": np.sin}
BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _array(node: ast.AST, env: dict):
    """Evaluate the small validated scalar subset without the CasADi compiler."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_array(node.operand, env)
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](_array(node.left, env), _array(node.right, env))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in UNARY
    ):
        (a,) = node.args
        return UNARY[node.func.id](_array(a, env))
    raise ValueError("Outside the restricted observation check")


def integrate(
    formula: dict, rows: list[dict], decay: float, order: int = 20
) -> np.ndarray:
    """Propagate without an RK step or access to any output past its initial value."""
    (target,) = formula["equations"]
    tree = (
        RestrictedParser()
        .parse(formula["equations"][target], location="replay")
        .tree.body
    )
    x, w = np.polynomial.legendre.leggauss(order)
    f = (x + 1) / 2
    t = np.asarray([r["time"] for r in rows])
    dt = np.diff(t, axis=1)
    env = dict(formula["parameters"])
    for name in rows[0]["inputs"]:
        a = np.asarray([r["inputs"][name] for r in rows])
        env[name] = a[:, :-1, None] + np.diff(a, axis=1)[:, :, None] * f
    with np.errstate(divide="raise", over="raise", invalid="raise"):
        zero = _array(tree, env | {target: 0.0})
        for probe in (1.0, -0.6):
            if not np.allclose(
                _array(tree, env | {target: probe}),
                zero - probe * decay,
                atol=2e-10,
                rtol=1e-12,
            ):
                raise ValueError("The equation does not have the declared decay")
        delta = 0.5 * dt * ((zero * np.exp(-decay * dt[:, :, None] * (1 - f))) @ w)
    out = np.empty_like(t, dtype=float)
    out[:, 0] = [r["targets"][target][0] for r in rows]
    carry = np.exp(-decay * dt)
    for j in range(dt.shape[1]):
        out[:, j + 1] = carry[:, j] * out[:, j] + delta[:, j]
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite validation wave")
    return out


def _check(i: int, entry: dict) -> dict:
    law = panel.draw()[i]
    events = panel.simulate(law, panel.FRESH + i, assess.EVENTS, order=48)
    actual = np.asarray([r["targets"]["y"] for r in events])
    sd = entry["scale"]
    truth = np.asarray(entry["series"]["observed"])
    errors = []
    waves = []
    matches = []
    cache = {}
    for draw in entry["draws"].values():
        for method in METHODS:
            choice = draw["scores"][method]
            key = choice["curve"]
            if key not in cache:
                cache[key] = integrate(choice["formula"], events, panel.positive.RATE)
            pred = cache[key]
            original = np.asarray(entry["series"]["curves"][key])
            reproduced = np.mean(((original[:, 1:] - truth[:, 1:]) / sd) ** 2, axis=1)
            matches.append(float(np.max(np.abs(reproduced - choice["event_nmse"]))))
            new = float(np.mean(((pred[:, 1:] - actual[:, 1:]) / sd) ** 2))
            errors.append(abs(new - choice["fresh"]))
            waves.append(float(np.max(np.abs(pred - original))) / sd)
    return {
        "forecasts": len(errors),
        "max_truth_change": float(np.max(abs(truth - actual))) / sd,
        "max_event_recalculation": max(matches),
        "max_nmse_change": max(errors),
        "max_wave_change_in_sd": max(waves),
    }


def check(root: Path) -> dict:
    receipt, rows = assess.load(root)
    path = root / "verification"
    with _lock(path):
        pin = sealed_write(
            path / "plan.json",
            {
                "synthetic_only": True,
                "assessment": receipt["artifact_sha256"],
                "code": content_hash(Path(__file__).read_text()),
            },
        )["artifact_sha256"]
        scores = []
        for i in range(len(rows)):
            key = study.case(i)
            scores.append(locks.stage(path, key, pin, partial(_check, i, rows[key])))
        out = {k: max(v[k] for v in scores) for k in scores[0] if k != "forecasts"}
        out["comparisons"] = sum(row["forecasts"] for row in scores)
        out["events_per_comparison"] = assess.EVENTS
        return sealed_write(path / "summary.json", {"plan": pin, "results": out})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(check(cli.parse_args().root))
