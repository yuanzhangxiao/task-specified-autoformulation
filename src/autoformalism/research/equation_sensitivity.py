"""Rank additional equation blocks using a single training rollout and Jacobian.

Residuals are signed prediction errors in training SD units. All derivatives
use the supplied optimizer coordinates. A nomination is a refitting experiment,
never permission to adopt the step, reject an equation or alter a requirement.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import equation_scopes
from autoformalism.research.fit_protection import ROUND_OFF

# At most a quarter of a scaled coordinate and 0.0025 SD per column RMS.
RADIUS = 0.25
RELATIVE_GAIN = 1e-4


@dataclass(frozen=True)
class Objective:
    """A named metric on a trajectory, a contrast, or a fixed sample window."""

    name: str
    tangent: np.ndarray
    target: bool = False

    def gram(self):
        return self.tangent.T @ self.tangent / len(self.tangent)


def levels(errors, names, events, *, exclude=(), focus=None, selected=None):
    """Default to the worst output over eligible events, or a single worst event
    for single-output systems. All other levels remain individually protected.
    """
    if (
        len(set(names)) != len(names)
        or not names
        or not events
        or errors.ndim != 3
        or errors.shape[2] == 0
        or errors.shape[:2]
        != (len(names), sum(s.stop - s.start for s in events.values()))
        or not set(exclude) < events.keys()
        or not np.isfinite(errors).all()
    ):
        raise ValueError("Invalid level measurements")
    cursor = 0
    eligible = {}
    for k, s in events.items():
        if s.step not in (None, 1) or s.start != cursor or s.stop <= s.start + 1:
            raise ValueError("Invalid event boundaries")
        cursor = s.stop
        if k not in exclude:
            eligible[k] = np.mean(errors[:, s.start + 1 : s.stop, 0] ** 2, axis=1)
    selected = sorted(eligible) if selected is None else list(selected)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= eligible.keys()
    ):
        raise ValueError("Invalid focus events")
    if focus is None:
        score = np.mean([eligible[k] for k in selected], axis=0)
        focus = names[int(np.argmax(score))]
        if len(names) == 1:
            selected = [max(selected, key=lambda k: eligible[k][0])]
    if focus not in names:
        raise ValueError("Unknown focus output")
    return (
        focus,
        selected,
        [
            Objective(
                f"level/{k}/{n}",
                errors[j, s.start + 1 : s.stop],
                n == focus and k in selected,
            )
            for k, s in events.items()
            for j, n in enumerate(names)
        ],
    )


def _trial(grams, target, scale, lower, upper, slacks, idx):
    """Minimize target mean square subject to convex quadratic loss limits.

    Keep the full J'J term even for perfect predictions. Constraining only
    the loss gradient leaves such predictions completely unprotected.
    """
    if not idx:
        return {"status": "ready", "reduction": 0.0, "step": []}
    columns = np.array([0, *[i + 1 for i in idx]])
    units = np.r_[1.0, scale[idx]]
    q = grams[:, columns][:, :, columns] / units[None, :, None] / units[None, None, :]
    objective = q[target].mean(axis=0)
    # Discard constant guards and normalize each remaining row in trust units.
    norm = np.maximum(
        np.linalg.norm(q[:, 0, 1:], axis=1) * 2,
        RADIUS * np.linalg.norm(q[:, 1:, 1:], axis=(1, 2)),
    )
    moving = norm > 0
    h = q[moving, 1:, 1:] / norm[moving, None, None]
    g = 2 * q[moving, 0, 1:] / norm[moving, None]
    cap = ROUND_OFF * 0.5 / norm[moving]
    linear = slacks[:, columns] / units[None, :]
    size = np.linalg.norm(linear[:, 1:], axis=1)
    mask = linear[:, 0] < RADIUS * np.sum(abs(linear[:, 1:]), axis=1)
    a = linear[mask] / np.maximum(size[mask, None], 1e-12)
    obj_scale = max(np.linalg.norm(objective[0, 1:]), 1e-14)

    gradient = objective[0, 1:]
    curvature = objective[1:, 1:]

    def change(x):
        return (2 * gradient + curvature @ x) @ x

    def slack(x):
        return np.r_[cap - (g + h @ x) @ x, a[:, 0] + a[:, 1:] @ x]

    low = np.maximum(-RADIUS, lower[idx] * units[1:])
    high = np.minimum(RADIUS, upper[idx] * units[1:])
    result = minimize(
        lambda x: change(x) / obj_scale,
        np.zeros(len(idx)),
        jac=lambda x: 2 * (gradient + curvature @ x) / obj_scale,
        method="SLSQP",
        bounds=list(zip(low, high, strict=True)),
        constraints={
            "type": "ineq",
            "fun": slack,
            "jac": lambda x: np.vstack((-g - 2 * (h @ x), a[:, 1:])),
        },
        options={"ftol": 1e-10, "maxiter": 200},
    )
    x = result.x
    delta = change(x)
    feasible = (
        result.success
        and np.isfinite(x).all()
        and np.isfinite(delta)
        and np.all((x >= low) & (x <= high))
        and np.all(slack(x) >= -1e-8)
        and np.max((g + h @ x) @ x * norm[moving], initial=0.0) <= ROUND_OFF
        and delta <= 1e-12
    )
    if not feasible:
        return {"status": "unresolved", "reason": str(result.message)}
    return {
        "status": "ready",
        "reduction": float(max(0.0, -delta)),
        "step": (x / units[1:]).tolist(),
        "at_radius": bool(np.max(abs(x)) >= RADIUS - 1e-7),
    }


def _blocks(scopes):
    for name, b in scopes["equations"].items():
        if b["keys"]:
            yield (name,), b["keys"]
    for b in scopes["shared"]:
        yield tuple(b["owners"]), b["keys"]


def _edges(grams, target, metrics, indices):
    out = []
    for i, m in enumerate(metrics):
        q = grams[i]
        out.append(
            {
                "metric": m.name,
                "focus": bool(target[i]),
                "prediction_rms": float(np.sqrt(np.trace(q[indices][:, indices]))),
                "loss_gradient": (2 * q[0, indices]).tolist(),
                "loss_gradient_norm": float(2 * np.linalg.norm(q[0, indices])),
            }
        )
    return out


def rank(spec, fit, free, metrics, lo, hi, *, base=(), slacks=None):
    """Try singles and pairs, including compensators without direct target effect."""
    scope = equation_scopes.describe(spec, fit, free)
    if scope["status"] != "ready":
        return scope
    n = len(free)
    blocks = dict(_blocks(scope))
    eligible = {k for keys in blocks.values() for k in keys}
    if (
        not metrics
        or len(set(base)) != len(base)
        or not set(base) <= eligible
        or any(type(m.target) is not bool or not m.name for m in metrics)
        or len({m.name for m in metrics}) != len(metrics)
        or any(
            not len(m.tangent)
            or m.tangent.shape != (len(m.tangent), n + 1)
            or not np.isfinite(m.tangent).all()
            for m in metrics
        )
    ):
        raise ValueError("Invalid residual or equation selection")
    lo, hi = map(np.asarray, (lo, hi))
    slacks = np.empty((0, n + 1)) if slacks is None else np.asarray(slacks)
    if (
        lo.shape != (n,)
        or hi.shape != (n,)
        or not np.all((lo <= 0) & (hi >= 0) & (lo < hi))
        or slacks.ndim != 2
        or slacks.shape[1] != n + 1
        or not np.isfinite(slacks).all()
        or np.any(slacks[:, 0] < 0)
    ):
        raise ValueError("Invalid bounds or infeasible anchor")
    target = np.array([m.target for m in metrics], dtype=bool)
    if not target.any():
        raise ValueError("Missing target")
    grams = np.stack([m.gram() for m in metrics])
    if not np.isfinite(grams).all():
        raise ValueError("Invalid sensitivity")
    loss = float(grams[target, 0, 0].mean())
    scale = np.maximum(1.0, np.sqrt(np.diag(grams.mean(axis=0))[1:]) / 0.01)
    edges = []
    candidates = []
    for owners, keys in blocks.items():
        idx = [free.index(k) + 1 for k in keys]
        edges.append(
            {
                "owners": list(owners),
                "keys": keys,
                "effects": _edges(grams, target, metrics, idx),
            }
        )
        if set(keys) - set(base):
            candidates.append(owners)
    trials = {}
    for count in range(3):
        for group in combinations(candidates, count):
            keys = sorted(set(base).union(*(blocks[g] for g in group)))
            idx = [free.index(k) for k in keys]
            trial = _trial(grams, target, scale, lo, hi, slacks, idx)
            if trial["status"] == "ready":
                v = np.zeros(n + 1)
                v[0] = 1.0
                v[[i + 1 for i in idx]] = trial["step"]
                trial["predicted_loss_change"] = dict(
                    zip(
                        (m.name for m in metrics),
                        ((grams @ v) @ v - grams[:, 0, 0]).tolist(),
                        strict=True,
                    )
                )
            trials[group] = trial | {"keys": keys, "add": [list(g) for g in group]}
    baseline = trials[()]
    threshold = max(ROUND_OFF, RELATIVE_GAIN * loss)
    chosen = None
    if baseline["status"] == "ready":
        for group, t in trials.items():
            if not group or t["status"] != "ready":
                continue
            t["increment"] = t["reduction"] - baseline["reduction"]
            subsets = [trials[k] for k in combinations(group, len(group) - 1)]
            if any(s["status"] != "ready" for s in subsets):
                continue
            t["over_subset"] = t["reduction"] - max(s["reduction"] for s in subsets)
            if min(t["increment"], t["over_subset"]) > threshold and (
                not chosen or t["reduction"] > chosen["reduction"] + threshold
            ):
                chosen = t
    unresolved = sum(t["status"] != "ready" for t in trials.values())
    return {
        "status": "nominated"
        if chosen
        else "unresolved"
        if unresolved
        else "no_local_gain",
        "threshold": threshold,
        "scope": scope,
        "loss": loss,
        "base": baseline,
        "chosen": chosen,
        "trials": list(trials.values()),
        "unresolved": unresolved,
        "metrics": [
            {"name": m.name, "loss": float(q[0, 0]), "target": m.target}
            for m, q in zip(metrics, grams, strict=True)
        ],
        "edges": edges,
        "training_only": True,
        "diagnostic_only": True,
        "change_locked_decision": False,
    }
