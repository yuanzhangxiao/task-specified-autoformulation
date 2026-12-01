"""Fit a smooth source-dependent meal response with an exact lagged basis."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from scripts import t2_meal_history_fits as hist

SIZES = (12, 24, 48, 96)
TAU = 8.0
RIDGE = 1e-5


def coordinates(reference, rows):
    """Construct current and filtered sources. The measured outputs enter at t=0."""
    sys = hist._system(reference, rows, "linear_memory")
    f = sys.forcing
    lag = hist.sequence.base.ode._lag
    zeros = np.zeros_like(f.g0)
    meal = lag(f.meal, zeros, 60.0, f.dt)
    gate = meal / (0.2 + meal)
    cols = []
    for x in (sys.gp / reference["parent"]["normalizers"]["Gp"][1], f.gt, f.egp):
        cols.extend((x - x[:, :1], x - lag(x, x[:, 0], 20.0, f.dt)))
    cols.extend((meal, lag(f.meal, zeros, 12.0, f.dt)))
    return sys, np.stack(cols, axis=-1), gate


def centers(x, gate, size):
    """Cover fitting-source values by deterministic farthest-point traversal."""
    active = x[:, ::4][gate[:, ::4] > 0.01]
    scale = (
        np.maximum(active.std(axis=0), 0.03) if len(active) else np.ones(x.shape[-1])
    )
    if not len(active):
        return np.zeros((1, x.shape[-1])), scale, 1.0
    a = active / scale
    indices = [int(np.argmin(np.sum((a - a.mean(axis=0)) ** 2, axis=1)))]
    nearest = np.sum((a - a[indices[0]]) ** 2, axis=1)
    while len(indices) < size and nearest.max() > 1e-10:
        indices.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, np.sum((a - a[indices[-1]]) ** 2, axis=1))
    c = a[indices]
    dist = cdist(c, c)
    np.fill_diagonal(dist, np.inf)
    width = float(max(0.4, np.median(dist.min(axis=1)) * 1.35)) if len(c) > 1 else 1.0
    return c, scale, width


def basis(x, gate, c, scale, width):
    flat = x.reshape(-1, x.shape[-1]) / scale
    distances = cdist(flat, c, "sqeuclidean").reshape(*gate.shape, len(c))
    return gate[..., None] * np.exp(-distances / (2 * width**2))


def _lag_basis(x, dt):
    e, t, k = x.shape
    flat = x.transpose(0, 2, 1).reshape(e * k, t)
    return (
        hist.sequence.base.ode._lag(flat, np.zeros(e * k), TAU, dt)
        .reshape(e, k, t)
        .transpose(0, 2, 1)
    )


def _ridge(x, y, w):
    """Solve the shared-coefficient, strictly convex penalized least-squares problem."""
    design = (x * w[..., None]).reshape(-1, x.shape[-1])
    values = (y * w).ravel()
    gram = design.T @ design + np.eye(x.shape[-1]) * (RIDGE * len(values))
    return solve(gram, design.T @ values, assume_a="pos")


def _base_i(sys):
    f = sys.forcing
    return hist.sequence.base.ode._lag(
        np.maximum(sys.drive, 0), f.i0, sys.insulin_tau, f.dt
    )


def _disposal(sys, insulin):
    f = sys.forcing
    im, ins = sys.insulin_normalizer
    action = hist.sequence.base.ode._lag(
        (insulin - im) / ins, (f.i0 - im) / ins, sys.action_tau, f.dt
    )
    return sys.d_base + sys.d_action * sys.disposal_scale * action


def fit(reference, rows, size):
    """Fit two shared correction laws from the parent's identical training cohort."""
    ids = [r["trajectory_id"] for r in rows]
    if (
        size not in SIZES
        or not ids
        or any(not i.startswith("train_") for i in ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(reference["parent"]["fit_ids"])
    ):
        raise ValueError("Unexpected basis size or training cohort")
    sys, x, gate = coordinates(reference, rows)
    f = sys.forcing
    c, scale, width = centers(x, gate, size)
    kernel = basis(x, gate, c, scale, width)
    response = _lag_basis(kernel, f.dt)
    i_base = _base_i(sys)
    obs_i, obs_u = (
        np.stack([hist.sequence.base.ode._vector(r, "targets", n) for r in rows])
        for n in ("I", "U")
    )
    if obs_i.min() <= 0 or i_base.min() <= 0:
        raise ValueError("The log-response fit requires positive training insulin")
    # Approximate squared error in concentration units when fitting the log ratio.
    w = np.maximum(0.15, obs_i / reference["parent"]["scales"]["I"])
    alpha = _ridge(
        response[:, :: f.substeps][:, 1:],
        np.log(obs_i / i_base[:, :: f.substeps])[:, 1:],
        w[:, 1:],
    )
    i = i_base * np.exp(np.clip(response @ alpha, -3, 3))
    residual = (
        obs_u - (f.uii + _disposal(sys, i))[:, :: f.substeps]
    ) / sys.disposal_scale
    beta = _ridge(
        kernel[:, :: f.substeps][:, 1:], residual[:, 1:], np.ones_like(residual[:, 1:])
    )
    return {
        "reference": reference,
        "size": size,
        "centers": c.tolist(),
        "scale": scale.tolist(),
        "width": width,
        "alpha": alpha.tolist(),
        "beta": beta.tolist(),
        "fit_ids": ids,
        "linear_solves": 2,
    }


def predict(ep, row):
    """Roll out the insulin log response, then propagate it into disposal."""
    sys, x, gate = coordinates(ep["reference"], [row])
    f = sys.forcing
    c, scale, a, b = [
        np.asarray(ep[k], dtype=float) for k in ("centers", "scale", "alpha", "beta")
    ]
    width = ep["width"]
    if (
        ep["size"] not in SIZES
        or c.ndim != 2
        or c.shape[1] != x.shape[-1]
        or not 0 < len(c) <= ep["size"]
        or a.shape != (len(c),)
        or b.shape != a.shape
        or scale.shape != (c.shape[1],)
        or np.any(scale <= 0)
        or not np.isfinite(width)
        or width <= 0
        or any(not np.isfinite(v).all() for v in (a, b, scale, c))
    ):
        raise ValueError("Invalid local response parameters")
    kernel = basis(x, gate, c, scale, width)
    r = hist.sequence.base.ode._lag(kernel @ a, np.zeros_like(f.i0), TAU, f.dt)
    i = _base_i(sys) * np.exp(np.clip(r, -3, 3))
    u = f.uii + np.maximum(_disposal(sys, i) + sys.disposal_scale * (kernel @ b), 0)
    out = {n: arr[0, :: f.substeps] for n, arr in (("Gp", sys.gp), ("I", i), ("U", u))}
    if any(not np.isfinite(v).all() or v.min() < -1e-10 for v in out.values()):
        raise ValueError("Unqualified local response forecast")
    return out
