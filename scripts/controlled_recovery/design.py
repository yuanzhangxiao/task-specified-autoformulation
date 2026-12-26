"""Training designs for held-input comparisons under common preparation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.feedback_paths.public import Brief


@dataclass(frozen=True)
class Event:
    time: np.ndarray
    signals: dict[str, np.ndarray]
    fixed: dict[str, float]
    targets: dict[str, np.ndarray]


@dataclass(frozen=True)
class Step:
    on: int
    start: int
    plateau: int
    end: int
    step: float


def _vector(raw, n: int | None = None) -> np.ndarray:
    """Reject incomplete or nonnumeric arrays rather than interpolating them."""
    a = np.asarray(raw)
    if (
        a.ndim != 1
        or a.dtype.kind not in "iuf"
        or not a.size
        or (n is not None and a.size != n)
    ):
        raise ValueError("Expected a complete numeric sequence")
    v = a.astype(float, copy=False)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite sequence")
    return v


def _signals(values: dict, names: list[str], n: int) -> dict[str, np.ndarray]:
    if not isinstance(values, dict) or values.keys() != set(names):
        raise ValueError("Mismatched public channels")
    return {k: _vector(values[k], n) for k in names}


def event(brief: Brief, row: dict) -> Event:
    """Use the complete public series, never the trajectory identifier."""
    roles = brief.task.roles
    if row.get("split", "train") != "train":
        raise ValueError("Expected public training data")
    time = _vector(row.get("time"))
    if not np.all(time[1:] > time[:-1]):
        raise ValueError("Expected strictly increasing times")
    if ("inputs" in row and "external_inputs" in row) or (
        "covariates" in row and "fixed_covariates" in row
    ):
        raise ValueError("Ambiguous input representation")
    supplied = row.get("inputs", row.get("external_inputs", {}))
    fixed = row.get("covariates", row.get("fixed_covariates", {}))
    if not isinstance(fixed, dict) or fixed.keys() != set(roles["fixed_covariates"]):
        raise ValueError("Mismatched covariates")
    return Event(
        time,
        _signals(supplied, roles["external_inputs"], time.size)
        | _signals(row.get("auxiliaries", {}), roles["auxiliaries"], time.size),
        {k: float(_vector([v])[0]) for k, v in fixed.items()},
        _signals(row.get("targets", {}), roles["targets"], time.size),
    )


def forecast(item: Event, curve: dict) -> dict[str, np.ndarray]:
    """A public replay must reproduce all measured starts literally."""
    values = _signals(curve, list(item.targets), item.time.size)
    if any(values[k][0] != x[0] for k, x in item.targets.items()):
        raise ValueError("Fitted curve changed a measured start")
    return values


def first_move(index: int, item: Event, name: str) -> tuple[Step | None, str]:
    """Find the first monotone move and its uninterrupted, isolated plateau."""
    t, x = item.time, item.signals[name]
    changes = np.flatnonzero(x[1:] != x[:-1])
    if not len(changes):
        return None, "constant"
    start = int(changes[0])
    flat = np.flatnonzero(x[start + 2 :] == x[start + 1 : -1])
    if not len(flat):
        return None, "no_plateau"
    plateau = start + 1 + int(flat[0])
    move = x[start : plateau + 1]
    if not (np.all(move[1:] > move[:-1]) or np.all(move[1:] < move[:-1])):
        return None, "nonmonotone"
    next_change = changes[changes > plateau]
    end = int(next_change[0]) if len(next_change) else len(t) - 1
    if end - plateau < 2 or t[end] - t[plateau] < 0.1 * (t[-1] - t[0]):
        return None, "short_plateau"
    if any(
        np.any(v[start : end + 1] != v[start])
        for k, v in item.signals.items()
        if k != name
    ):
        return None, "concurrent_change"
    amount = float(x[plateau]) - float(x[start])
    if not np.isfinite(amount):
        raise ValueError("Nonfinite step")
    return Step(index, start, plateau, end, amount), ""


def matches(a: Event, b: Event, source: str, end: int) -> bool:
    """Require exact matching up to the endpoint. Later forcing is irrelevant."""
    prefix = slice(None, end + 1)
    return (
        np.array_equal(a.time[prefix], b.time[prefix])
        and a.fixed == b.fixed
        and all(x[0] == b.targets[k][0] for k, x in a.targets.items())
        and np.all(b.signals[source][prefix] == a.signals[source][0])
        and all(
            np.array_equal(x[prefix], b.signals[k][prefix])
            for k, x in a.signals.items()
            if k != source
        )
    )
