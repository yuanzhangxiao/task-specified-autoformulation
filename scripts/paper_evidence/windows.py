"""Assess what any equally sensitive output law can do on fixed hidden paths.

Only the fitted state vectors determine which windows to compare. Compare
actual outputs after matching. The resulting bounds concern the specified
solver map with these trajectories and one fixed scalar decay.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .response import Readout, rk4_weights


def nearest(paths: dict[str, np.ndarray], query: np.ndarray) -> tuple[str, int, float]:
    """Nearest trajectory segment in RMS Euclidean distance, equally spaced knots."""
    q = np.asarray(query, float)
    if q.ndim != 2 or len(q) < 2 or not q.shape[1] or not np.isfinite(q).all():
        raise ValueError("Invalid query")
    choices = []
    for name, path in paths.items():
        p = np.asarray(path, float)
        if p.ndim != 2 or p.shape[1] != q.shape[1] or not np.isfinite(p).all():
            raise ValueError("Incompatible state coordinates")
        if len(p) < len(q):
            continue
        pieces = np.lib.stride_tricks.sliding_window_view(p, len(q), axis=0)
        err = pieces - q.T
        d2 = np.einsum("ijk,ijk->i", err, err)
        k = int(d2.argmin())
        choices.append((float(d2[k]), name, k))
    if not choices:
        raise ValueError("No training path long enough")
    value, name, i = min(choices)
    return name, i, float(np.sqrt(value / len(q)))


def compare(obs: Readout, step: float, first, second, ends) -> dict:
    """Bound the error at four endpoints via actual RK4 stage differences."""
    a, b = (np.asarray(h, float) for h in (first, second))
    y = np.asarray(ends, float)
    if (
        a.ndim != 3
        or a.shape != b.shape
        or not len(a)
        or a.shape[1:] != (4, len(obs.slopes))
        or y.shape != (2, 2)
        or not np.isfinite(y).all()
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Mismatched hidden paths or endpoints")
    r, w = rk4_weights(obs.decay, step)
    weights = np.power(r, np.arange(len(a) - 1, -1, -1))[:, None] * w
    rho = r ** len(a)
    mass = float(weights.sum())
    distance = float(np.sum(weights * np.linalg.norm(a - b, axis=-1)))
    observed = y[:, 1] - rho * y[:, 0]
    gap = float(abs(observed[0] - observed[1]))
    allowed = obs.lipschitz * distance
    return {
        "retention": rho,
        "weight": mass,
        "measured_drives": (observed / mass).tolist(),
        "frozen_drives": [float(np.sum(weights * obs.drive(h)) / mass) for h in (a, b)],
        "weighted_distance": distance / mass,
        "drive_gap": gap / mass,
        "drive_gap_limit": allowed / mass,
        "endpoint_bound": max(gap - allowed, 0.0) / (2 * (1 + rho)),
    }


def comparisons(
    events: dict[str, dict],
    stages: dict[str, np.ndarray],
    obs: Readout,
    parts: int,
    width: int,
) -> Iterator[dict]:
    """Compare every nonoverlapping block with the closest training window.

    Use a different event for a training query. Do not refit any model.
    """
    t = np.asarray(next(iter(events.values()))["time"], float)
    if (
        len(t) < 2
        or width <= 0
        or parts <= 0
        or (len(t) - 1) % width
        or not np.allclose(np.diff(t), t[1] - t[0], rtol=0, atol=1e-12)
        or any(not np.array_equal(t, row["time"]) for row in events.values())
    ):
        raise ValueError("Need one shared regular grid tiled by complete blocks")
    train = {
        k: np.asarray(d["hidden"])
        for k, d in events.items()
        if d["event"].startswith("train_")
    }
    for name, record in sorted(events.items()):
        pool = {k: v for k, v in train.items() if k != name}
        for i in range(0, len(t) - 1, width):
            key, j, rms = nearest(pool, np.asarray(record["hidden"][i : i + width + 1]))
            pair = ((name, i), (key, j))
            ends = [
                [events[k]["measured"][idx] for idx in (s, s + width)] for k, s in pair
            ]
            paths = [stages[k][parts * s : parts * (s + width)] for k, s in pair]
            evidence = compare(obs, float(t[1] - t[0]) / parts, *paths, ends)
            yield {
                "query": name,
                "start": float(t[i]),
                "end": float(t[i + width]),
                "match": key,
                "match_start": float(t[j]),
                "match_end": float(t[j + width]),
                "rms_distance": rms,
                **evidence,
            }
