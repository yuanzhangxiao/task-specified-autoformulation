"""Numerical-only backstop fitted without outcomes from a requested schedule.

Filters act on the piecewise linear interpolants of *features at knots*.
The map is causal, continuous at a knot and bounded for arbitrarily long
finite schedules at fixed coefficients. It is not an equation certificate.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations_with_replacement
from math import fsum
from statistics import median

import numpy as np

from scripts.feedback_paths import integrate, issue
from scripts.feedback_paths.public import Brief
from scripts.independent_verifier.training import Training
from scripts.joint_construction import deploy

TIMES = (1 / 32, 1 / 8, 1 / 2, 2.0)
RIDGE = (0.1, 1e-3, 1e-5, 1e-7)
FAILURES = (ArithmeticError, np.linalg.LinAlgError)


def _inputs(b: Brief, q: dict) -> np.ndarray:
    """Order signals by public role, not spelling. Use measured starts only."""
    issue.schedule_only(b, [q])
    raw = q["inputs"] | q["auxiliaries"] | q["covariates"] | q["initial"]
    return np.column_stack(
        [np.broadcast_to(raw[b.keys[k]], (len(q["time"]),)) for k in (*b.u, *b.y)]
    ).astype(float)


def groups(b: Brief, rows: list[dict]) -> list[list[int]]:
    """Never train on a repeated schedule and start held out in the same fold."""
    design = defaultdict(list)
    for idx, row in enumerate(rows):
        q = integrate.inputs(row)
        stamp = tuple(q["time"]), tuple(_inputs(b, q).ravel())
        design[stamp].append(idx)
    return list(design.values())


def _targets(b: Brief, row: dict) -> np.ndarray:
    return np.column_stack([row["targets"][b.keys[k]] for k in b.y]).astype(float)


def _scales(b: Brief, rows: list[dict]) -> dict:
    x = np.vstack([_inputs(b, integrate.inputs(r)) for r in rows])
    y = np.vstack([_targets(b, r) for r in rows])
    sd = np.std(y, axis=0)
    durations = [float(r["time"][-1] - r["time"][0]) for r in rows]
    if np.any(sd <= 0) or not np.isfinite(sd).all() or min(durations) <= 0:
        raise ArithmeticError("No target scale in a fitting complement")
    domains = [b.task.domains[b.keys[k]] for k in b.y]
    if set(domains) - {"unspecified", "signed", "nonnegative"}:
        raise ArithmeticError("Unsupported target domain")
    root = [d == "nonnegative" for d in domains]
    if np.any(y[:, root] < 0):
        raise ArithmeticError("Measurements outside declared domain")
    return {
        "duration": float(median(durations)),
        "center": x.mean(axis=0).tolist(),
        "spread": np.where(np.ptp(x, axis=0) > 0, x.std(axis=0), 0).tolist(),
        "sd": sd.tolist(),
        "root": root,
    }


def filters(time, features: np.ndarray, tau) -> np.ndarray:
    """Exact zero-start lag at each knot, including small step-size limits."""
    dt = np.diff(np.asarray(time, float))
    tau = np.asarray(tau, float)
    if (
        not np.all(dt > 0)
        or not np.all(tau > 0)
        or len(features) != len(time)
        or not np.isfinite(dt).all()
        or not np.isfinite(tau).all()
    ):
        raise ValueError("Invalid filter grid")
    h = dt[:, None] / tau
    a = -np.expm1(-h)
    # Linear forcing ramp. Evaluate (h-1+exp(-h))/h without cancellation.
    ramp = np.empty_like(h)
    small = h < 1e-4
    z = h[small]
    ramp[small] = z * (0.5 + z * (-1 / 6 + z * (1 / 24 - z / 120)))
    ramp[~small] = 1 - a[~small] / h[~small]
    out = np.zeros((len(time), len(tau), features.shape[1]))
    for i in range(len(dt)):
        out[i + 1] = (
            out[i]
            + a[i, :, None] * (features[i] - out[i])
            + ramp[i, :, None] * (features[i + 1] - features[i])
        )
    return out.reshape(len(time), -1)


def design(b: Brief, q: dict, spec: dict) -> np.ndarray:
    """Constant drive, input histories, common known starts and products."""
    raw = _inputs(b, q)
    spread = np.asarray(spec["spread"])
    centered = raw - spec["center"]
    x = np.tanh(np.divide(centered, spread, out=np.zeros_like(raw), where=spread > 0))
    pairs = combinations_with_replacement(x.T, 2)
    features = np.column_stack([np.ones(len(x)), x, *(i * j for i, j in pairs)])
    return filters(q["time"], features, spec["duration"] * np.array(TIMES))


def _fit(
    b: Brief, rows: list[dict], penalties: tuple[float, ...], work: dict
) -> list[dict]:
    spec = _scales(b, rows)
    blocks, outcomes = [], []
    for r in rows:
        x = design(b, integrate.inputs(r), spec)[1:]
        y = _targets(b, r) / spec["sd"]
        y[:, spec["root"]] = np.sqrt(y[:, spec["root"]])
        weight = 1.0 / np.sqrt(len(rows) * len(x))
        blocks.append(weight * x)
        outcomes.append(weight * (y[1:] - y[0]))
    X, Y = np.vstack(blocks), np.vstack(outcomes)
    gram = X.T @ X
    rhs = X.T @ Y
    fitted = []
    for penalty in penalties:
        work["linear_solves"] += 1
        beta = np.linalg.solve(gram + penalty * np.eye(len(gram)), rhs)
        if not np.isfinite(beta).all():
            raise ArithmeticError("Nonfinite fallback")
        fitted.append(spec | {"penalty": penalty, "theta": beta.tolist()})
    return fitted


def predict(b: Brief, fitted: dict, q: dict) -> dict[str, list[float]]:
    """No clipping, use only the supplied forcing, covariates and initial values."""
    keys = [b.keys[k] for k in b.y]
    start = [q["initial"][k] for k in keys]
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        delta = design(b, q, fitted)[1:] @ np.asarray(fitted["theta"])
        sd = np.asarray(fitted["sd"])
        root = fitted["root"]
        pred = start + sd * delta
        offset = np.asarray(start)[root] / sd[root]
        pred[:, root] = sd[root] * (np.sqrt(offset) + delta[:, root]) ** 2
    if not np.isfinite(pred).all():
        raise ArithmeticError("Nonfinite fallback")
    curves = {
        key: [first, *values.tolist()]
        for key, first, values in zip(keys, start, pred.T, strict=True)
    }
    if deploy.check(b, q, curves):
        raise ArithmeticError("Invalid fallback")
    return curves


def _error(b: Brief, row: dict, curves: dict, sd: list[float]) -> float:
    err = (_targets(b, {"targets": curves})[1:] - _targets(b, row)[1:]) / sd
    return float(np.mean(err**2))


def train(t: Training) -> dict:
    """Select with true design omissions, fitting every scale inside each fold."""
    b, rows = t.brief, t.rows
    folds = groups(b, rows)
    work = {"linear_solves": 0, "designs": len(folds)}
    info = {"work": work, "folds": folds, "fitted": None, "omission_loss": None}
    if len(folds) < 2 or t.noisy or not t.measured.all():
        return info | {"status": "no_eligible_complements"}
    errors = [[] for _ in RIDGE]
    base = []
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for fold in folds:
                retained = [r for i, r in enumerate(rows) if i not in fold]
                options = _fit(b, retained, RIDGE, work)
                for i in fold:
                    q = integrate.inputs(rows[i])
                    base.append(
                        _error(b, rows[i], deploy.constant(q, b), options[0]["sd"])
                    )
                    for m, values in zip(options, errors, strict=True):
                        values.append(_error(b, rows[i], predict(b, m, q), m["sd"]))
            avg = [fsum(e) / len(rows) for e in errors]
            check = fsum(base) / len(rows)
            if not np.isfinite([*avg, check]).all():
                raise ArithmeticError("Undefined omitted-training scores")
            i = int(np.argmin(avg))
            info.update(persistence_loss=check, options=avg, omission_loss=avg[i])
            if not avg[i] < check:
                return info | {"status": "keep_persistence"}
            (model,) = _fit(b, rows, (RIDGE[i],), work)
            loss = fsum(
                _error(b, r, predict(b, model, integrate.inputs(r)), model["sd"])
                for r in rows
            ) / len(rows)
            if not np.isfinite(loss):
                raise ArithmeticError("Undefined refit error")
            return info | {
                "status": "available",
                "fitted": model,
                "training_loss": loss,
            }
    except FAILURES as exc:
        return info | {"status": "unresolved_" + type(exc).__name__}
