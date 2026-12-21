"""Bind dimensionless shapes to existing graph arguments and test one gain.

All fit coefficients and initializers of the original parent remain fixed.
These are nonlinear, input-only response checks for a proposed change. They
do not confer mechanical or scientific acceptance on a modified model.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate
from scripts.curve_families import search

from . import diagnose, flow


def bind(law: flow.Law, index: int, scales: dict, shapes: tuple[str, ...]):
    """Bind using the same grammar as the staged family experiment.

    Only generated internal coordinates enter parsing. Even the model's
    actual signal names need never be usable programming language symbols.
    """
    import casadi as ca

    port = law.ports[index]
    names = {
        k: f"coord{i}"
        for i, k in enumerate(law.levels)
        if k in scales and k in port.sources
    }
    pool = search.menu({k: {"text": v} for k, v in names.items()}, shapes)
    if not pool:
        raise ValueError("No valid varying argument")
    x, u = [
        ca.SX.sym(k, law.core.size1_in(i)) for i, k in enumerate(("state", "signal"))
    ]
    eta = ca.SX.zeros(len(law.ports))
    fixed = ca.SX(law.point)
    values = law.core(x, u, fixed, eta)[2]
    axes = {
        v: ca.tanh((values[law.levels.index(k)] - scales[k][0]) / scales[k][1])
        for k, v in names.items()
    }
    parser = RestrictedParser()
    phi = ca.vertcat(
        *(_translate(ca, parser.parse(expr, location="binding"), axes) for expr in pool)
    )
    p = ca.SX.sym("gain", len(pool))
    change = ca.dot(p, phi)
    if port.mode in ("coefficient", "speed"):
        # Multiplication by (1+tanh(change)) preserves the sign and shared scale.
        change = ca.tanh(change)
    elif port.mode not in ("rate", "algebraic", "additive"):
        raise ValueError("Unsupported type of equation change")
    eta[index] = change
    f, y, _ = law.core(x, u, fixed, eta)
    fn = ca.Function("bound", [x, u, p, ca.SX.sym("empty", 0)], [f, y, values])
    amended = flow.Law(
        fn,
        law.levels,
        law.targets,
        [],
        np.zeros(len(pool)),
        list(range(len(pool))),
        law.schedules,
    )
    return amended, list(pool.values())


def nomination(
    residual: np.ndarray,
    columns: np.ndarray,
    sizes: tuple[int, ...],
    options: list[dict],
):
    """Rank each single new direction by fitting its gain on the other events."""
    if (
        sum(sizes) != residual.size
        or residual.ndim != 1
        or len(sizes) < 3
        or min(sizes) <= 0
        or columns.shape != (len(residual), len(options))
        or not options
        or not np.all(np.isfinite(residual))
        or not np.all(np.isfinite(columns))
    ):
        raise ValueError("Unaligned training events or invalid sensitivities")
    splits = np.cumsum((0, *sizes))
    events = [(columns[a:b], residual[a:b]) for a, b in pairwise(splits)]
    num = [v.T @ r for v, r in events]
    den = [np.sum(v * v, axis=0) for v, _ in events]
    total = sum(den)
    use = total > 0
    if not use.any():
        return None
    scores = []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, (v, r) in enumerate(events):
            d = sum(a for j, a in enumerate(den) if j != i)
            n = sum(a for j, a in enumerate(num) if j != i)
            g = np.divide(n, d, out=np.zeros_like(n), where=d > 0)
            scores.append(np.sum((r[:, None] - v * g) ** 2, axis=0))
        losses = np.mean(scores, axis=0)
        pick = min(np.flatnonzero(use), key=lambda j: (losses[j], j))
        gain = float(sum(num)[pick] / total[pick])
    return {
        "index": int(pick),
        "binding": options[pick],
        "gain": gain,
        "residual_score": float(losses[pick]),
        "directions": len(options),
    }


def check_one(law, parts, index, scales, shapes, obs, sd, parent):
    """Reintegrate the best local direction at three shared step fractions."""
    if parts > 32:
        return {"status": "no finer mesh"}
    changed, options = bind(law, index, scales, shapes)
    curves, jac, _, detail = flow.sensitivities(changed, parts)
    if diagnose.gap(curves, parent, sd) > 1e-8:
        raise ValueError("Zero gain changed the forecast")
    errors = [(o - p)[:, :, None] for o, p in zip(obs, parent, strict=True)]
    sizes = tuple((len(v) - 1) * len(sd) for v in obs)
    result = nomination(
        diagnose._weight(errors, sd).ravel(), diagnose._weight(jac, sd), sizes, options
    )
    if result is None:
        return {"status": "flat", "directions": len(options)}
    out = []
    for fraction in (1.0, 0.5, 0.25):
        a = np.zeros(len(options))
        a[result["index"]] = fraction * result["gain"]
        try:
            y = flow.simulate(changed, parts, theta=a)[0]
            fine = flow.simulate(changed, 2 * parts, theta=a)[0]
            grid = diagnose.gap(y, fine, sd)
            loss = diagnose._mse(fine, obs, sd)
            if not np.isfinite(grid + loss) or grid > 1e-5:
                raise ArithmeticError("Unresolved rollout")
            out.append({"fraction": fraction, "loss": loss, "grid": grid})
        except ArithmeticError:
            out.append({"fraction": fraction, "loss": None})
    eligible = [q for q in out if q["loss"] is not None]
    best = min(eligible, key=lambda q: q["loss"]) if eligible else None
    return result | {
        "status": "replayed" if best else "unresolved",
        "response": detail,
        "trials": out,
        "best": best,
    }
