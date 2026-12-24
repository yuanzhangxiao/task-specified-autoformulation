"""Compile proposed observations against schedules and trajectories with no data fit."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np

from . import dynamics, questions

TOLERANCES = (0.01, 0.05, 0.10)
PRIMARY = 0.05


@dataclass(frozen=True)
class Test:
    cue: str
    event: str
    window: str
    statistic: str

    def __post_init__(self):
        if (
            not self.cue
            or self.event not in questions.PRIORITIES
            or self.window not in questions.WINDOWS
            or self.statistic not in questions.FEATURES
        ):
            raise ValueError("Unregistered observation")

    @classmethod
    def proposed(cls, answer: dict):
        return cls(
            answer["input"], answer["event"], answer["window"], answer["statistic"]
        )


@dataclass(frozen=True)
class Window:
    event_index: int
    start: float
    stop: float
    statistic: str

    def __post_init__(self):
        if (
            self.event_index < 0
            or self.statistic not in questions.FEATURES
            or not -math.inf < self.start < self.stop < math.inf
        ):
            raise ValueError("Ill-posed interval")


def _series(times, series):
    t, v = np.asarray(times, float), np.asarray(series, float)
    if (
        t.ndim != 1
        or len(t) < 2
        or t.shape != v.shape
        or not np.isfinite([t, v]).all()
        or not np.all(np.diff(t) > 0)
    ):
        raise ValueError("Expected increasing times and an aligned finite series")
    return t, v


def excursion(times, values):
    """Exact absolute area for linear interpolation, even across a zero crossing."""
    t, v = _series(times, values)
    x = v - v[0]
    m = np.abs(x)
    i = int(m.argmax())
    peak = m[i]
    if peak == 0:
        return None
    a, b = m[:-1], m[1:]
    turn = (x[:-1] < 0) & (x[1:] > 0) | (x[:-1] > 0) & (x[1:] < 0)
    avg = (a + b) / 2
    avg[turn] -= a[turn] * b[turn] / (a[turn] + b[turn])
    area = float(np.dot(np.diff(t), avg))
    if not 0 < area < math.inf:
        raise ValueError("Unusable cue")
    return {
        "largest_peak": float(peak),
        "largest_area": area,
        "broadest": float(area / peak),
        "briefest": -float(area / peak),
        "time": float(t[i]),
    }


def direction(a: float, b: float, threshold: float) -> str:
    if not np.isfinite([a, b, threshold]).all() or threshold < 0:
        raise ValueError("Invalid numerical resolution")
    return "same" if abs(a - b) <= threshold else ("single" if a > b else "rival")


def controlled(rival: str, sign: int, answer: dict) -> dict:
    """Check the submitted signed prediction with the analytic step and pulse laws."""

    def value(kind):
        return dynamics.isolated(
            kind,
            answer["wave"],
            questions.AMPLITUDES[answer["amplitude"]],
            questions.MOMENTS[answer["read_at"]],
            sign,
        )

    a, b = value("single"), value(rival)
    return {
        "single": a,
        "rival": b,
        "actual": direction(a, b, 1e-12),
        "gap": abs(a - b),
    }


def controls(rival: str, sign: int) -> list:
    return [
        controlled(rival, sign, {"wave": wav, "amplitude": u, "read_at": t})
        for wav, u, t in itertools.product(
            ("step", "pulse"), questions.AMPLITUDES, questions.MOMENTS
        )
    ]


class Menu:
    """One observable level at a time. Event selection uses only public inputs."""

    def __init__(self, events: list, reference_time: float, cues: list[str]):
        if (
            not events
            or not 0 < reference_time < math.inf
            or not cues
            or len(set(cues)) != len(cues)
            or any("targets" in r for r in events)
        ):
            raise ValueError("Expected public schedules and a reference timescale")
        self.tau = reference_time
        self.times = [np.asarray(r["time"], float) for r in events]
        self.signals = {
            cue: [excursion(e["time"], e["inputs"][cue]) for e in events]
            for cue in cues
        }
        self.entries = {}
        self.index = {}
        for v in itertools.product(
            cues, questions.PRIORITIES, questions.WINDOWS, questions.FEATURES
        ):
            design = Test(*v)
            window, reason = self.resolve(design)
            self.entries[design] = (window, reason)
            if window:
                self.index.setdefault(window, design)

    def resolve(self, test: Test) -> tuple[Window | None, str | None]:
        rows = self.signals[test.cue]
        present = [i for i, v in enumerate(rows) if v is not None]
        if not present:
            return None, "constant_input"
        # Use the first event in the public order in case of ties. No retries.
        j = max(present, key=lambda i: rows[i][test.event])
        anchor = rows[j]["time"]
        t = self.times[j]
        low, high = questions.WINDOWS[test.window]
        a, b = anchor + self.tau * low, anchor + self.tau * high
        if b > t[-1] + 1e-12 * (t[-1] - t[0]):
            return None, "short_followup"
        return Window(j, a, min(b, float(t[-1])), test.statistic), None

    def value(self, w: Window, values) -> float:
        t, v = _series(self.times[w.event_index], values)
        if w.start < t[0] or w.stop > t[-1]:
            raise ValueError("No extrapolation permitted")
        inside = t[(t > w.start) & (t < w.stop)]
        knots = np.r_[w.start, inside, w.stop]
        y = np.interp(knots, t, v)
        if w.statistic == "maximum":
            return float(y.max())
        if w.statistic == "minimum":
            return float(y.min())
        return float(np.trapezoid(y, knots) / (w.stop - w.start))


def one_test(
    menu: Menu, win: Window, target: str, sd: float, first: dict, other: dict
) -> dict:
    """Predict a difference. Its sign and size do not depend on observed outcomes."""
    j = win.event_index
    if not 0 < sd < math.inf:
        raise ValueError("Missing training scale")
    if any(q["warnings"] or not q["curves"] for q in (first, other)):
        return {"issue": "numerical_or_domain"}
    a, b = [menu.value(win, v["curves"][j][target]) for v in (first, other)]
    resolution = max(1.0e-8, 4 * (first["gap"] + other["gap"]))
    return {
        "issue": None,
        "single": a,
        "rival": b,
        "actual": direction(a, b, resolution * sd),
        "gap": abs(a - b) / sd,
        "guard": resolution,
    }


def field(menu: Menu, target: str, sd: float, first: dict, other: dict) -> dict:
    return {w: one_test(menu, w, target, sd, first, other) for w in menu.index}


def pick(menu: Menu, tests: dict, eligible: Iterable[Test]) -> Test | None:
    """Maximize predicted separation, ignoring duplicates, before scoring outcomes."""
    allowed = set(eligible)
    if not allowed <= menu.entries.keys():
        raise ValueError("Unregistered design")
    best = None
    gap = 0.0
    for test, (window, _) in menu.entries.items():
        if window is None or test not in allowed:
            continue
        r = tests[window]
        if not r["issue"] and r["gap"] > max(gap, r["guard"]):
            best = test
            gap = r["gap"]
    return best


def result(menu: Menu, test: Test | None, contrasts: dict) -> dict:
    if test is None:
        return {"issue": "no_test"}
    window, why = menu.entries[test]
    if why:
        return {"issue": why, "test": asdict(test)}
    return {"test": asdict(test), "location": asdict(window), **contrasts[window]}


def agreement(a: float, b: float, tol: float) -> str:
    """a and b are absolute errors in training SD. Tolerances include the endpoints."""
    if min(a, b, tol) < 0 or not np.isfinite([a, b, tol]).all():
        raise ValueError("Invalid tolerance or error")
    return {
        (True, True): "both",
        (True, False): "single",
        (False, True): "rival",
        (False, False): "neither",
    }[a <= tol, b <= tol]


def assess(prediction: dict, observed: float, sd: float) -> dict:
    if prediction["issue"] or not 0 < sd < math.inf or not math.isfinite(observed):
        raise ValueError("Missing or unsupported observation")
    a, b = [abs(prediction[k] - observed) / sd for k in ("single", "rival")]
    gap = prediction["gap"]
    return {
        "observed": observed,
        "error_single": a,
        "error_rival": b,
        "nearest": direction(b, a, prediction["guard"]),
        "first_match": min(a, b),
        "both_match": max(a, b),
        "status": agreement(a, b, PRIMARY),
        "sensitivity": [agreement(a, b, t) for t in TOLERANCES],
        "disjoint": gap > 2 * PRIMARY,
    }
