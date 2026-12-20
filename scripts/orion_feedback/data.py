"""Role-only, signed SISO data. Numeric ordering makes labels immaterial."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np

REQUEST = {"time", "initial", "inputs", "auxiliaries", "covariates"}


@dataclass(frozen=True)
class Event:
    t: np.ndarray
    u: np.ndarray
    y: np.ndarray


def _array(values: list, size: int) -> np.ndarray:
    if not (
        isinstance(values, list)
        and len(values) == size
        and all(type(z) in (float, int) and isfinite(z) for z in values)
    ):
        raise ValueError("Expected a finite series aligned to the time grid")
    return np.asarray(values, dtype=float)


def _one(row: dict, role: str) -> str:
    d = row.get(role)
    if not isinstance(d, dict) or len(d) != 1:
        raise ValueError(f"Expected one {role} channel")
    name = next(iter(d))
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a channel label")
    return name


def event(row: dict, source: str, target: str, *, training: bool) -> Event:
    """A prediction request contains no target trajectory, even if ignored."""
    role = "targets" if training else "initial"
    expected = (
        (REQUEST - {"initial"}) | {"targets", "trajectory_id"} if training else REQUEST
    )
    if not isinstance(row, dict) or set(row) != expected:
        raise ValueError("Expected an exact training or input-only schema")
    if row["auxiliaries"] != {} or row["covariates"] != {}:
        raise ValueError("Additional roles require another constructor")
    if _one(row, "inputs") != source or _one(row, role) != target or source == target:
        raise ValueError("Channel roles changed or overlap")
    if not isinstance(row["time"], list) or len(row["time"]) < (5 if training else 2):
        raise ValueError("Need a time grid with enough samples")
    n = len(row["time"])
    t = _array(row["time"], n)
    if np.min(np.diff(t)) <= 0:
        raise ValueError("Expected increasing time")
    y = row[role][target]
    return Event(
        t,
        _array(row["inputs"][source], n),
        _array(y, n) if training else _array([y], 1),
    )


def normalize(s: dict, e: Event) -> Event:
    return Event(
        (e.t - e.t[0]) / s["time"],
        (e.u - s["input_origin"]) / s["input"],
        (e.y - s["output_origin"]) / s["output"],
    )


def prepare(rows: list[dict]) -> tuple[str, str, dict, list[Event]]:
    """Use a common scale and time unit estimated only from the fitting subset."""
    if not isinstance(rows, list) or len(rows) < 2 or not isinstance(rows[0], dict):
        raise ValueError("Need multiple training events")
    source, target = _one(rows[0], "inputs"), _one(rows[0], "targets")
    data = [event(r, source, target, training=True) for r in rows]
    data.sort(key=lambda e: (tuple(e.t), tuple(e.u), tuple(e.y)))
    u = np.concatenate([e.u for e in data])
    y = np.concatenate([e.y for e in data])
    center = float(np.mean([e.u[0] for e in data]))
    spread = float(np.max(np.abs(u - center)))
    sd = float(y.std())
    if not spread > 0 or not sd > 0 or not np.ptp(u) > 0:
        raise ValueError("Unexcited input or constant output")
    duration = float(np.median([e.t[-1] - e.t[0] for e in data]))
    speed = np.concatenate([np.gradient(e.y, e.t) for e in data])
    rms = float(np.sqrt(np.mean(speed**2)))
    scale = float(np.clip(sd / rms if rms > 0 else duration, duration / 64, duration))
    s = {
        "time": scale,
        "input_origin": center,
        "input": spread,
        "output_origin": float(y.mean()),
        "output": sd,
    }
    if not all(isfinite(v) for v in s.values()):
        raise ValueError("Nonfinite normalization")
    return source, target, s, [normalize(s, e) for e in data]


def start_evidence(data: list[Event]) -> dict:
    """Only pin a positive decay rate if matched starts agree over the whole grid."""
    pairs = []
    numer = denom = 0.0
    for x, y in combinations(data, 2):
        if not np.array_equal(x.t, y.t) or not np.array_equal(x.u, y.u):
            continue
        delta = x.y - y.y
        if abs(delta[0]) < 1e-5:
            continue
        ratio = delta / delta[0]
        pairs.append((x.t, ratio))
        valid = ratio > 1e-5
        numer -= float(x.t[valid] @ np.log(ratio[valid]))
        denom += float(x.t[valid] @ x.t[valid])
    rate = numer / denom if denom > 0 else 0.0
    gap = None
    if 0.01 <= rate <= 5.0:
        gap = max(float(np.max(abs(r - np.exp(-rate * t)))) for t, r in pairs)
    return {
        "pairs": len(pairs),
        "decay": rate if gap is not None and gap <= 1e-6 else None,
        "maximum_ratio_error": gap,
        "scope": "Same supplied schedule and grid with distinct measured starts",
    }
