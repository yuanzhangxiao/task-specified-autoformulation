"""Name-blind summaries of estimation data and a common set of driver arguments."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .records import Sample

MODES = ("lag", "cascade", "adapt", "ring", "velocity", "integral")


def drivers(x: np.ndarray) -> dict[str, np.ndarray]:
    """Only legal inputs enter. Output values never enter an ODE driver."""
    single = {f"x{i + 1}": col for i, col in enumerate(x.transpose(2, 0, 1))}
    out = single.copy()
    for (a, u), (b, v) in combinations(single.items(), 2):
        out[a + "+" + b] = (u + v) / np.sqrt(2)
        out[a + "-" + b] = (u - v) / np.sqrt(2)
        out[a + "*" + b] = u * v
    return out


def corr(a, b):
    u = a - np.mean(a)
    v = b - np.mean(b)
    return float(np.sum(u * v) / max(np.sqrt(np.sum(u * u) * np.sum(v * v)), 1e-20))


def lag_summary(x: np.ndarray, y: np.ndarray, lags: list[int]):
    """Use within-record pairs only. Signs and delays are descriptive."""
    series = []
    for j in lags:
        v = x[:, : x.shape[1] - j]
        w = y[:, j:]
        series.append((corr(v, w), corr(v * v, w)))
    effect, delay = max(
        (max(map(abs, pair)), h) for h, pair in zip(lags, series, strict=True)
    )
    sign = x[:, : x.shape[1] - delay].ravel()
    response = y[:, delay:].ravel()
    bins = np.array_split(np.argsort(sign, kind="stable"), 7)
    shape = [
        [round(float(np.mean(u[idx])), 3) for u in (sign, response)] for idx in bins
    ]
    return {
        "lag": delay,
        "score": round(effect, 4),
        "profile": np.round(series, 3).tolist(),
        "bins": shape,
    }


def summarize(s: Sample) -> dict:
    scaled = s.x / s.rms
    y = (s.y - np.mean(s.y)) / max(float(np.std(s.y)), 1e-14)
    n = s.x.shape[1]
    lags = sorted(
        {
            0,
            1,
            2,
            3,
            4,
            6,
            *np.geomspace(1, max(1, n // 3), 10).round().astype(int).tolist(),
        }
    )
    all_values = {
        key: lag_summary(col, y, lags) for key, col in drivers(scaled).items()
    }
    ordered = sorted(all_values, key=lambda k: -all_values[k]["score"])
    return {
        "records": len(y),
        "samples": n,
        "lags_in_samples": lags,
        "input_rms": np.round(s.rms, 6).tolist(),
        "level_and_square": {k: all_values[k] for k in ordered[:5]},
        "other_scores": {k: all_values[k]["score"] for k in ordered[5:20]},
    }
