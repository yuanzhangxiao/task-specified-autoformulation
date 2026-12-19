"""Fixed-rate gain profiling with simultaneous constraints on levels and differences.

The linear forecast subspace is determined before evaluating a gain. No linearity
of a rate, product or an unrestricted state trajectory is presumed. A failed
numerical projection is never an infeasibility certificate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import fit_protection
from autoformalism.research import trajectory_function_fitting as tf
from autoformalism.research.input_contrast_revision import POLICY

from . import measure, structure


def _gram(a):
    return a.T @ a / len(a)


def _cap(gram, limit):
    out = gram / max(limit, 1e-14)
    out[0, 0] -= 1
    return out


def _ineq(line):
    mat = np.zeros((line.size, line.size))
    mat[0, :] = line * 0.5
    mat[:, 0] += line * 0.5
    return mat


def _offset(values, observed):
    out = values.copy()
    out[:, 0] -= observed
    return out


@dataclass
class Problem:
    levels: np.ndarray
    response: np.ndarray
    peak: np.ndarray
    constraints: np.ndarray


def build(blocks: dict, curves: dict, ref: dict, pair: dict) -> Problem:
    """Columns are the starting forecast and its gain directions for one output.

    All other outputs have zero sensitivity in this block. Enforcing caps for
    just the moving output at each event also protects that event's mean.
    """
    target = pair["target"]
    sd = ref["scales"][target]
    caps = fit_protection.limits(ref)
    slack = fit_protection.ROUND_OFF * 0.4
    bounds, all_levels = [], []
    for name, block in blocks.items():
        y = np.asarray(curves[name]["observed"][target])
        error = _offset(block, y)
        mat = _gram(error[1:] / sd)
        all_levels.append(mat)
        bounds.append(_cap(mat, caps["events"][name][target] + slack))
    levels = np.mean(all_levels, axis=0)
    total_gain = len(ref["scales"]) * (caps["nmse"] - ref["nmse"])
    limit = min(caps["per_target"][target], ref["per_target"][target] + total_gain)
    bounds.append(_cap(levels, limit + slack))
    response = peak = None
    for p in ref["contrasts"]["pairs"]:
        if p["target"] != target or not p["informative"]:
            continue
        z = (blocks[p["on"]] - blocks[p["off"]])[p["start"] :]
        _, y, _ = measure.changes(p, curves)
        ratio = z[np.argmax(abs(y))] / p["observed"]
        diff = ratio.copy()
        diff[0] -= 1.0
        if measure.key(pair) == measure.key(p):
            response = _gram(_offset(z, y) / p["rms"])
            peak = np.outer(diff, diff)
        elif p["adequate"]:
            # Leave a sliver of the previous slack for independent replay.
            amp = POLICY["max_relative_peak_error"]
            rms = POLICY["max_relative_rmse"]
            amp -= min(1e-5, max(0, amp - p["shape"]["peak_error"]) * 0.1)
            rms -= min(1e-5, max(0, rms - p["relative_rmse"]) * 0.1)
            high = diff.copy()
            high[0] -= amp
            low = -diff
            low[0] -= amp
            bounds.extend(
                [_ineq(high), _ineq(low), _cap(_gram(_offset(z, y) / p["rms"]), rms**2)]
            )
        elif p["sign_ok"]:
            bounds.append(_ineq(-ratio))
    if response is None:
        raise ValueError("The requested pair has no measured contrast")
    return Problem(levels, response, peak, np.array(bounds))


def basis(
    model: dict, rows: list[dict], target: str, keys: list[str]
) -> dict[str, np.ndarray]:
    """Finite shifts in jointly affine coordinates, using the fine RK grid."""
    spec, fit = model["spec"], model["fit"]
    names = sorted(fit["scales"])
    k = names.index(target)
    fine = tf.replay_grid(fit["rk4_substeps"])[1]
    if keys != structure.linear(model, rows, target):
        raise ValueError("Require a certified, isolated affine block")
    solver = tf._Rollout(spec["graph"], spec["formula"], names, fine)
    train = tf._rows(rows, "train")
    records = [solver.record(row) for row in train]

    def run(p):
        return [a[k] for a, _ in solver.run(records, [p[n] for n in solver.parameters])]

    p = fit["parameters"]
    first = run(p)
    blocks = [np.zeros((len(y), 1 + len(keys))) for y in first]
    for block, y in zip(blocks, first, strict=True):
        block[:, 0] = y
    for i, n in enumerate(keys, 1):
        shift = max(1.0, abs(p[n]))
        shifted = run(p | {n: p[n] + shift})
        for block, value, y in zip(blocks, shifted, first, strict=True):
            block[:, i] = (value - y) / shift
    return {row.trajectory_id: x for row, x in zip(train, blocks, strict=True)}


def minimize_quadratic(
    problem: Problem, mix: float, *, iterations: int = 90
) -> tuple[np.ndarray, dict]:
    """Normalize by training units, whiten and solve a small convex subproblem."""
    h = (
        problem.response
        + problem.peak
        + mix * problem.levels / max(problem.levels[0, 0], 1e-8)
    )
    scales = np.sqrt(np.maximum(np.diag(h)[1:], 1e-18))
    eigen, rot = np.linalg.eigh(h[1:, 1:] / scales[:, None] / scales[None, :])
    transform = np.eye(len(h))
    transform[1:, 1:] = (rot / np.sqrt(np.maximum(eigen, 1e-9))[None, :]) / scales[
        :, None
    ]
    H = transform.T @ h @ transform
    Q = transform.T @ problem.constraints @ transform
    if not np.isfinite(H).all() or not np.isfinite(Q).all():
        raise ValueError("Nonfinite sensitivity")

    def loss(z):
        x = np.r_[1.0, z]
        hx = H @ x
        return float(x @ hx), 2 * hx[1:]

    def safe(z):
        x = np.r_[1.0, z]
        return -(Q @ x) @ x

    def derivative(z):
        return -2 * (Q @ np.r_[1.0, z])[:, 1:]

    z0 = np.zeros(len(scales))
    out = minimize(
        loss,
        z0,
        jac=True,
        method="SLSQP",
        constraints={"type": "ineq", "fun": safe, "jac": derivative},
        options={"maxiter": iterations, "ftol": 1e-10},
    )
    x = transform @ np.r_[1.0, out.x]
    if not np.all(np.isfinite(x)):
        raise ArithmeticError("Nonfinite projection")
    # This is the best possible contrast for an unconstrained affine block,
    # ignoring protected pairs, levels and peak. Numerical diagnostic only.
    sub = problem.response
    floor = sub[0, 0] - sub[0, 1:] @ np.linalg.pinv(sub[1:, 1:]) @ sub[1:, 0]
    return x[1:], {
        "iterations": int(out.nit),
        "success": bool(out.success),
        "status": int(out.status),
        "max_violation": max(0.0, float(-min(safe(out.x)))),
        "relative_rmse_floor_estimate": float(np.sqrt(max(floor, 0))),
        "relative_rmse": float(np.sqrt(max(x @ sub @ x, 0))),
        "relative_peak_error": float(np.sqrt(max(x @ problem.peak @ x, 0))),
        "target_nmse": max(0.0, float(x @ problem.levels @ x)),
    }


def profile(
    model: dict,
    rows: list[dict],
    curves: dict,
    ref: dict,
    pair: dict,
    *,
    mix: float = 0.01,
) -> tuple[dict, dict]:
    """A warm start only. Replay, score and qualify the candidate separately."""
    target = pair["target"]
    keys = structure.linear(model, rows, target)
    if not keys:
        return model, {"keys": [], "rollouts": 0, "status": "no isolated affine block"}
    blocks = basis(model, rows, target, keys)
    problem = build(blocks, curves, ref, pair)
    move, info = minimize_quadratic(problem, mix)
    params = dict(model["fit"]["parameters"])
    for k, v in zip(keys, move, strict=True):
        params[k] += float(v)
    return structure.bind(
        model, model["spec"], params, model["id"] + "/projected"
    ), dict(info, keys=keys, rollouts=1 + len(keys))
