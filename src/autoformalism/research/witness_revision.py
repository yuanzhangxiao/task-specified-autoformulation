"""Finite equation-family expansion driven by discrepancies in whole-event peaks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import permutations
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import find_peaks

PROTOCOL = "peak-witness-family-expansion-1"


def _peaks(t: np.ndarray, y: np.ndarray, start: int, minimum: float) -> list[dict]:
    indices, props = find_peaks(y[start:], prominence=minimum)
    return [
        {
            "index": int(i),
            "time": float(t[i]),
            "height": float(y[i]),
            "prominence": float(p),
        }
        for i, p in zip(indices + start, props["prominences"], strict=True)
    ]


def _alignment(
    actual: list[dict],
    forecast: list[dict],
    prominence: float,
    timing: float,
    height: float,
) -> tuple[list[tuple], list[dict]]:
    """Match local maxima in order, preferring prominent in-window matches.

    Dynamic programming minimizes the uncovered prominent pairs first, then
    the normalized discrepancy. Skipping a shallow forecast peak is free.
    """
    m, n = len(actual), len(forecast)
    prev = np.zeros((m + 1, n + 1), dtype=np.uint8)
    table = [[(0, 0.0, 0.0) for _ in range(n + 1)] for _ in range(m + 1)]
    extra = [
        p["prominence"] / prominence if p["prominence"] >= prominence else 0.0
        for p in forecast
    ]
    for i in range(1, m + 1):
        table[i][0] = (0, float(i), 0.0)
        prev[i, 0] = 1
    for j in range(1, n + 1):
        table[0][j] = (0, table[0][j - 1][1] + extra[j - 1], 0.0)
        prev[0, j] = 2
    for i, obs in enumerate(actual, 1):
        for j, pred in enumerate(forecast, 1):
            dt = abs(pred["time"] - obs["time"]) / timing
            dh = abs(pred["height"] - obs["height"]) / height
            pr = pred["prominence"] / prominence
            count, loss, dist = table[i - 1][j - 1]
            match = (
                count - int(pr >= 1 and dt <= 1),
                loss + max(0.0, dt - 1) + max(0.0, dh - 1) + max(0.0, 1 - pr),
                dist + dt,
            )
            if pr < 1 and dt > 1:
                match = (0, float("inf"), float("inf"))
            a, b, c = table[i - 1][j]
            missing = (a, b + 1, c)
            a, b, c = table[i][j - 1]
            unused = (a, b + extra[j - 1], c)
            options = [match, missing, unused]
            op = min(range(3), key=options.__getitem__)
            table[i][j], prev[i, j] = options[op], op
    pairs, extras = [], []
    i, j = m, n
    while i or j:
        op = prev[i, j]
        if op == 0:
            pairs.append((actual[i - 1], forecast[j - 1]))
            i, j = i - 1, j - 1
        elif op == 1:
            pairs.append((actual[i - 1], None))
            i -= 1
        else:
            if extra[j - 1] > 0:
                extras.append(forecast[j - 1])
            j -= 1
    return pairs[::-1], extras[::-1]


def peak_witness(
    time: ArrayLike,
    observed: ArrayLike,
    predicted: ArrayLike,
    *,
    onset: float,
    prominence: float,
    timing: float,
    height: float,
) -> dict:
    """Measure sampled interior maxima from onset to the last supplied observation.

    Timing and height tolerances and minimum prominence are in the caller's
    units. The dimensionless loss sums excess errors divided by their
    tolerances. A missing peak costs one; an extra prominent peak costs its
    prominence in threshold units. Divide by the number of expected peaks
    (at least one) to keep schedules comparable. A near-timed low-prominence
    maximum supplies graded evidence for an expected peak that is too shallow.
    """
    t, y, pred = (np.asarray(v, dtype=float) for v in (time, observed, predicted))
    if (
        t.ndim != 1
        or len(t) < 2
        or y.shape != t.shape
        or pred.shape != t.shape
        or not np.isfinite([t, y, pred]).all()
        or np.any(np.diff(t) <= 0)
        or not np.isfinite([onset, prominence, timing, height]).all()
        or min(prominence, timing, height) <= 0
        or not t[0] <= onset <= t[-1]
    ):
        raise ValueError(
            "Require increasing time, matching finite curves and positive tolerances"
        )
    start = int(np.searchsorted(t, onset))
    obs = _peaks(t, y, start, prominence)
    all_pred = _peaks(t, pred, start, 0.0)
    pairs, extras = _alignment(obs, all_pred, prominence, timing, height)
    counts = {
        "extra": len(extras),
        "missing": 0,
        "shallow": 0,
        "mistimed": 0,
        "height": 0,
    }
    loss = sum(x["prominence"] / prominence for x in extras)
    matches = []
    for actual, estimate in pairs:
        if estimate is None:
            deficits = {"missing": 1.0}
        else:
            deficits = {
                "mistimed": max(
                    0.0, abs(actual["time"] - estimate["time"]) / timing - 1
                ),
                "height": max(
                    0.0, abs(actual["height"] - estimate["height"]) / height - 1
                ),
                "shallow": max(0.0, 1 - estimate["prominence"] / prominence),
            }
        issues = [name for name, v in deficits.items() if v > 0]
        loss += sum(deficits.values())
        for name in issues:
            counts[name] += 1
        matches.append({"observed": actual, "predicted": estimate, "issues": issues})
    return {
        "loss": float(loss / max(1, len(obs))),
        "passed": not any(counts.values()),
        "counts": counts,
        "matches": matches,
        "extra_peaks": extras,
        "observed_peaks": obs,
        "predicted_peaks": [v for v in all_pred if v["prominence"] >= prominence],
    }


def _name(name: str) -> bool:
    # Colons separate source symbols in canonical identifiers.
    return isinstance(name, str) and bool(name.strip()) and ":" not in name


@dataclass(frozen=True)
class Edit:
    """Replace a nonnegative dimensionless driver in an existing equation term."""

    kind: Literal["saturate", "gate"]
    source: str
    modifier: str | None = None

    def __post_init__(self):
        if (
            not _name(self.source)
            or self.kind not in ("saturate", "gate")
            or (self.kind == "saturate" and self.modifier is not None)
            or (
                self.kind == "gate"
                and (not _name(self.modifier) or self.modifier == self.source)
            )
        ):
            raise ValueError("Invalid revision or incompatible source symbols")

    @property
    def key(self) -> str:
        fields = (self.kind, self.source)
        return ":".join(fields if self.modifier is None else (*fields, self.modifier))

    @property
    def bounds(self) -> tuple[float, float]:
        return (0.0, 16.0) if self.kind == "saturate" else (-1.0, 1.0)

    def apply(self, drivers: Mapping[str, ArrayLike], coefficient: float) -> np.ndarray:
        """Evaluate a typed operation. Zero curvature/modulation recovers the parent."""
        lo, hi = self.bounds
        if not np.isfinite(coefficient) or not lo <= coefficient <= hi:
            raise ValueError("Revision coefficient outside its declared range")
        x = np.asarray(drivers[self.source], dtype=float)
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError("Require nonnegative, finite normalized source")
        if self.kind == "saturate":
            return x / (1 + coefficient * x)
        y = np.asarray(drivers[self.modifier], dtype=float)
        if x.shape != y.shape or not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError("Require aligned nonnegative, finite normalized modifier")
        return x * (1 + coefficient * (y / (1 + y)))


def edits(
    driver_names: Iterable[str], witnesses: Iterable[dict], *, level: int = 1
) -> tuple[Edit, ...]:
    """Generate at most d unary and d(d-1) binary edits, one coefficient per edit."""
    names = list(driver_names)
    if (
        len(set(names)) != len(names)
        or not all(_name(n) for n in names)
        or level not in (0, 1)
    ):
        raise ValueError(
            "Require unique declared sources and grammar level zero or one"
        )
    if not any(not w["passed"] for w in witnesses):
        return ()
    names.sort()
    initial = tuple(Edit("saturate", n) for n in names)
    if level == 0:
        return initial
    return initial + tuple(Edit("gate", n, m) for n, m in permutations(names, 2))


def support(
    parent_losses: ArrayLike, candidate_losses: ArrayLike, *, min_wins: int = 1
) -> dict:
    """Require lower mean witness loss and improvement on more events than regress."""
    old, new = (np.asarray(v, dtype=float) for v in (parent_losses, candidate_losses))
    if (
        old.shape != new.shape
        or old.ndim != 1
        or not len(old)
        or not np.isfinite([old, new]).all()
        or min(old.min(), new.min()) < 0
        or type(min_wins) is not int
        or min_wins < 1
    ):
        raise ValueError("Supply aligned nonnegative finite whole-event discrepancies")
    delta = old - new
    tol = 128 * np.finfo(float).eps * np.maximum(1.0, np.maximum(old, new))
    wins, losses = int(sum(delta > tol)), int(sum(delta < -tol))
    mean = float(delta.mean())
    return {
        "supported": bool(wins >= min_wins and wins > losses and mean > tol.mean()),
        "wins": wins,
        "losses": losses,
        "ties": len(old) - wins - losses,
        "mean_reduction": mean,
        "parent_mean": float(old.mean()),
        "candidate_mean": float(new.mean()),
    }


def expand_and_rank(
    driver_names: Iterable[str],
    parent_witnesses: Iterable[dict],
    profile: Callable[[Edit], dict],
    *,
    width: int = 2,
) -> dict:
    """Profile initial forms, expand unresolved families, and keep supported branches.

    The callback uses fitting events to supply per-profile support, rank
    (ascending), and whether *all* fitting criteria clear. Selection and
    omitted scores are deliberately outside this interface. A tie on rank
    prefers the unary edit and then its canonical name.
    """
    if type(width) is not int or width < 1:
        raise ValueError("Require a positive branch width")
    names, witnesses = tuple(driver_names), tuple(parent_witnesses)
    result = {
        "protocol": PROTOCOL,
        "profiles": {},
        "initial": [],
        "expanded": [],
        "stages": [],
        "shortlist": [],
        "reason": "No unresolved peak witness",
        "expanded_family": False,
    }
    ranks = {}
    for level in (0, 1):
        new = [e for e in edits(names, witnesses, level=level) if e.key not in ranks]
        if not new:
            if level == 1 and ranks:
                result["reason"] = "No admissible higher-order edit"
            elif any(not w["passed"] for w in witnesses):
                result["reason"] = "No eligible source"
            break
        keys = [e.key for e in new]
        result["initial" if level == 0 else "expanded"] = keys
        result["expanded_family"] = bool(level)
        for e in new:
            p = profile(e)
            if (
                type(p["resolved"]) is not bool
                or type(p["support"]["supported"]) is not bool
            ):
                raise ValueError("Profile decisions must be boolean")
            rank = np.atleast_1d(np.asarray(p["rank"], dtype=float))
            if rank.ndim != 1 or not len(rank) or not np.isfinite(rank).all():
                raise ValueError("Require finite, nonempty rank coordinates")
            if ranks and len(rank) != len(next(iter(ranks.values()))[1]):
                raise ValueError("Candidate rank coordinates must be aligned")
            ranks[e.key] = (not p["resolved"], tuple(rank), level, e.key)
            result["profiles"][e.key] = p
        survivors = sorted(
            (k for k, p in result["profiles"].items() if p["support"]["supported"]),
            key=ranks.__getitem__,
        )
        result["shortlist"] = survivors[:width]
        result["stages"].append(
            {
                "level": level,
                "generated": keys,
                "supported": survivors,
                "shortlist": list(result["shortlist"]),
            }
        )
        if any(result["profiles"][k]["resolved"] for k in survivors):
            result["reason"] = "Supported edit clears fitting checks"
            break
        result["reason"] = "Bounded grammar exhausted"
    return result
