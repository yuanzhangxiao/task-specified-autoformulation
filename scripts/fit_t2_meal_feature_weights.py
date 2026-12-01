"""Fit existing meal-response coefficients against level and shape residuals."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.signal import find_peaks

from scripts import t2_meal_local_response as local
from scripts import t2_meal_shape_audit as audit


def contrasts(rows: list[dict], mode: str) -> list[tuple]:
    """Collect fitting contrasts at insulin extrema and during late recovery."""
    if mode not in ("peak", "late", "both"):
        raise ValueError("Unknown meal objective")
    out = []
    for e, row in enumerate(rows):
        time = np.asarray(row["time"], dtype=float)
        insulin = np.asarray(row["targets"]["I"], dtype=float)
        meal = np.asarray(row["inputs"][local.hist.sequence.base.MEAL])
        starts = np.flatnonzero(meal > 0)
        if not len(starts):
            continue
        t0 = max(0, starts[0] - 1)
        if mode in ("late", "both") and time[-1] - time[t0] >= 60:
            # Linear interpolation on the observation grid, as in the scoring rule.
            t60 = time[-1] - 60
            j = min(len(time) - 2, np.searchsorted(time, t60, side="right") - 1)
            w = (t60 - time[j]) / (time[j + 1] - time[j])
            out.extend([(e, [-1], [1.0]), (e, [-1, j, j + 1], [1.0, w - 1.0, -w])])
        if mode in ("peak", "both"):
            active = insulin[t0:]
            peaks = find_peaks(active, prominence=audit.PROMINENCE)[0] + t0
            valleys = find_peaks(-active, prominence=audit.PROMINENCE)[0] + t0
            imax = t0 + int(np.argmax(active))
            out.append((e, [imax, t0], [1.0, -1.0]))
            for j in np.unique(np.r_[peaks, valleys, imax]):
                for off in (-audit.TIMING_MIN, audit.TIMING_MIN):
                    k = int(np.argmin(abs(time - time[j] - off)))
                    if k >= t0 and k != j:
                        out.append((e, [j, k], [1.0, -1.0]))
    return out


def fit(endpoint: dict, rows: list[dict], mode: str) -> dict:
    """Re-estimate the weights while preserving every source and center."""
    ids = [r["trajectory_id"] for r in rows]
    if (
        sorted(ids) != sorted(endpoint["fit_ids"])
        or len(set(ids)) != len(ids)
        or any(not i.startswith("train_") for i in ids)
    ):
        raise ValueError("Expected exactly the source fitting cohort")
    features = contrasts(rows, mode)
    if not features:
        return endpoint
    sys, x, gate = local.coordinates(endpoint["reference"], rows)
    f = sys.forcing
    kernel = local.basis(
        x,
        gate,
        np.asarray(endpoint["centers"]),
        np.asarray(endpoint["scale"]),
        endpoint["width"],
    )
    lag = local._lag_basis(kernel, f.dt)
    steps = slice(None, None, f.substeps)
    r, base = lag[:, steps], local._base_i(sys)
    y, u = (np.stack([row["targets"][k] for row in rows]) for k in ("I", "U"))
    a0 = np.asarray(endpoint["alpha"])
    sd = endpoint["reference"]["parent"]["scales"]["I"]

    # Full-curve residuals and the requested set of contrasts get equal total
    # weight. All residuals are in the same concentration units.
    def residual(z):
        values = [np.tensordot(v, z[e, t], axes=1) for e, t, v in features]
        tail = z.shape[2:]
        level = z[:, 1:].reshape(-1, *tail)
        return (
            np.concatenate(
                (level / np.sqrt(len(level)), np.asarray(values) / np.sqrt(len(values)))
            )
            / sd
        )

    def prediction(a):
        raw = r @ a
        pred = base[:, steps] * np.exp(np.clip(raw, -3, 3))
        return pred, raw

    def loss(a):
        err = residual(prediction(a)[0] - y)
        return err @ err + local.RIDGE * np.sum((a - a0) ** 2)

    a = a0.copy()
    for _ in range(4):
        fitted, raw = prediction(a)
        j = residual((fitted * (abs(raw) < 3))[..., None] * r)
        b = residual(fitted - y)
        delta = solve(
            j.T @ j + np.eye(len(a)) * local.RIDGE,
            j.T @ b + local.RIDGE * (a - a0),
            assume_a="pos",
        )
        proposals = [a, *(a - eta * delta for eta in (1.0, 0.5, 0.25, 0.125))]
        a = min(proposals, key=loss)
        if a is proposals[0]:
            break
    insulin = base * np.exp(np.clip(lag @ a, -3, 3))
    d = (u - (f.uii + local._disposal(sys, insulin))[:, steps]) / sys.disposal_scale
    beta = local._ridge(kernel[:, steps][:, 1:], d[:, 1:], np.ones_like(d[:, 1:]))
    return endpoint | {"alpha": a.tolist(), "beta": beta.tolist()}
