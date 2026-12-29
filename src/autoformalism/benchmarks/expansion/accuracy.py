"""Forecast error with its coverage, split by starting conditions.

The error of one output is its mean squared error over all samples after time zero,
divided by the population variance of that output over the clean fitting events with
their starts. Outputs, events and systems then get equal weight, one level at a time.
Noise, thinning, renaming and extra sensors never change the scale, because it always
comes from the clean version of the fitting events.

A mean over an incomplete roster is withheld, and the counts say why: missing, failed
or invalid events, or an output without variance in the fitting events. A median and a
worst value count such an event as infinite, so they still say something if most events
are there. An error beyond the floating-point range is infinite, the worst possible
score, and never drops out. A raw error keeps the numbers of complete curves that break
their start or value constraint. It is a diagnostic, never a substitute for the score.

A new start or command level outside the fitting range asks for extrapolation, so
those events are reported apart. The two flags are independent.

Two methods tie if their errors agree to six digits (:func:`advantage`). Otherwise two
programs that found the same model would win or lose by its last digits, and another
computer would name another winner.

Only the forecast events enter the error. Challenges and mandatory controls carry the
withheld consequences, so their coverage is counted apart and never hidden behind a
complete forecast.

A valid forecast can still leave the range that a quantity has by its meaning, such as a
fraction above one (see :mod:`ranges`). It can also be a curve that never moves. That is
the honest answer of some models, but also what a program writes when its model failed
and nobody marked the event. Both kinds are counted beside the valid events. The counts
change no error and no validity.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, inf, isfinite
from statistics import median

import numpy as np

from autoformalism.benchmarks.expansion import ranges
from autoformalism.benchmarks.expansion.answer_key import ROLES, Key, KeyFault
from autoformalism.benchmarks.expansion.submission import STATUS, Forecast, Submission

TIE = 1e-6  # part of the larger error by which two equal errors may differ
GROUPS = {  # which requested events a coverage count refers to
    "all requests": ROLES,
    "forecast events": ("forecast",),
    "challenges": ("challenge",),
    "mandatory controls": ("control",),
}
STRATA = {
    "all": lambda r: True,
    "start_inside": lambda r: not r["start_outside"],
    "start_outside": lambda r: r["start_outside"],
    "command_outside": lambda r: r["command_outside"],
    "both_inside": lambda r: not (r["start_outside"] or r["command_outside"]),
}


@dataclass(frozen=True)
class Reach:
    """Starts and command levels that a set of fitting events covers."""

    starts: Mapping[str, tuple[float, float]]
    commands: Mapping[str, tuple[float, float]]

    @classmethod
    def from_rows(cls, rows: Sequence[Mapping]) -> Reach:
        """Read public training rows, thinned or not: starts and inputs are complete."""

        def limits(values):
            return float(np.min(values)), float(np.max(values))

        return cls(
            {k: limits([r["targets"][k][0] for r in rows]) for k in rows[0]["targets"]},
            {
                k: limits([r["external_inputs"][k] for r in rows])
                for k in rows[0]["external_inputs"]
            },
        )

    def outside(self, schedule: Mapping) -> dict[str, list[str]]:
        """Channels whose start or command leaves the range of the fitting events."""

        def leaves(values, limits):
            return min(values) < limits[0] or max(values) > limits[1]

        return {
            "start": [
                k for k, v in schedule["initial"].items() if leaves([v], self.starts[k])
            ],
            "command": [
                k for k, v in schedule["inputs"].items() if leaves(v, self.commands[k])
            ],
        }


@dataclass(frozen=True)
class Fitting:
    """Error scales and covered ranges of one set of clean fitting events."""

    scales: Mapping[str, float]
    reach: Reach

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping]) -> Fitting:
        """Read public training rows. Thinned rows have no complete scale."""
        rows = list(rows)
        if not rows or any("observed" in r for r in rows):
            raise ValueError("use the clean fitting events on their full clock")
        scales = {}
        for k in rows[0]["targets"]:
            values = np.concatenate([np.asarray(r["targets"][k], float) for r in rows])
            with np.errstate(over="ignore", invalid="ignore"):
                varies = np.ptp(values) > 1e-12 * np.abs(values).max()  # not rounding
                scales[k] = float(values.std()) if varies else 0.0
            if not isfinite(scales[k]):  # it would turn every error into zero
                raise ValueError(f"the readings of {k} have no finite scale")
        return cls(scales, Reach.from_rows(rows))


# --------------------------------------------------------------------- one event
def errors(truth: Mapping, forecast: Forecast, scales: Mapping) -> dict:
    """Normalized error per output of a complete curve.

    None means that there is no complete curve or no scale. An error too large for a
    floating-point number is infinite.
    """
    out = {}
    for k, y in truth.items():
        if k not in forecast.targets or not scales[k] > 0:
            out[k] = None
            continue
        with np.errstate(over="ignore"):
            gap = (forecast.targets[k][1:] - np.asarray(y, float)[1:]) / scales[k]
            out[k] = float(np.mean(gap**2))
    return out


def _complete(statistic: Callable, values: Iterable[float | None]) -> float | None:
    """A statistic of a complete list. One missing value or no value withholds it."""
    values = list(values)
    if not values or None in values:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        return float(statistic(values))


def _mean(values: Iterable[float | None]) -> float | None:
    return _complete(np.mean, values)


def ranked(statistic: Callable, values: Iterable[float | None]) -> float | None:
    """A median or an extreme. A value that is missing counts as infinite."""
    values = [inf if v is None else v for v in values]
    return float(statistic(values)) if values else None


def event_record(
    truth: Mapping,
    forecast: Forecast,
    schedule: Mapping,
    fitting: Fitting,
    primary: Sequence[str],
    upper_bounds: Mapping[str, float] | None = None,
) -> dict:
    """Score one requested event.

    ``primary`` names the outputs that every sensor tier shares. Only they enter the
    event's error, so a tier with more sensors keeps the same outcome and scale.
    ``upper_bounds`` adds a description only: which outputs exceed their largest
    possible value, how often and how far.
    """
    found = errors(truth, forecast, fitting.scales)
    outside = fitting.reach.outside(schedule)
    raw = _mean(found[k] for k in primary)
    return {
        "status": forecast.status,
        "reason": forecast.reason,
        "fallback": forecast.fallback,
        "nmse": raw if forecast.valid else None,
        "raw_nmse": raw,
        "per_output": {k: found[k] for k in primary},
        "extra_outputs": {k: v for k, v in found.items() if k not in primary},
        "start_outside": bool(outside["start"]),
        "command_outside": bool(outside["command"]),
        "outside": outside,
        "beyond_range": ranges.beyond(forecast.targets, upper_bounds or {}),
        "constant": bool(forecast.targets)
        and all(bool(np.all(y == y[0])) for y in forecast.targets.values()),
    }


def system_records(
    system: str,
    key: Key,
    submission: Submission,
    fitting: Fitting,
    primary: Sequence[str],
    upper_bounds: Mapping[str, float] | None = None,
) -> list[dict]:
    """One record per requested event of a system, in the order of the request."""
    if not isinstance(key, Key):
        raise TypeError("check the answer key before scoring against it")
    if key.answers.keys() != submission.events.keys():
        raise ValueError("the submission was checked against another request")
    known = key.contract.domains
    if not primary or len(set(primary)) != len(primary) or set(primary) - set(known):
        raise KeyFault(f"{key.packet}: the shared outputs are not its targets")
    if fitting.scales.keys() != known.keys():
        raise KeyFault(f"{key.packet}: the error scales belong to other outputs")
    return [
        {"system": system, "slot": k, "event": a.event, "role": a.role}
        | event_record(
            a.targets, submission.events[k], a.schedule, fitting, primary, upper_bounds
        )
        for k, a in key.answers.items()
    ]


def coverage(key: Key, submission: Submission) -> dict[str, dict]:
    """Counts for all requests and apart for each role of an event."""
    return {
        name: Submission(
            {k: submission.events[k] for k, a in key.answers.items() if a.role in roles}
        ).coverage()
        for name, roles in GROUPS.items()
    }


def averaged(runs: Sequence[Sequence[Mapping]]) -> list[dict]:
    """One record per event for a method with several repetitions.

    The error of an event is the mean over the repetitions. One repetition without a
    valid forecast withholds it, as one missing event withholds a mean over events. The
    status is then the one of the first repetition that failed.
    """
    out = []
    for records in zip(*runs, strict=True):
        if len({(r["system"], r["event"]) for r in records}) != 1:
            raise ValueError("the repetitions answered different requests")
        lost = [r for r in records if r["status"] != "valid"]
        out.append(
            dict(lost[0] if lost else records[0])
            | {
                "fallback": any(r["fallback"] for r in records),
                "nmse": _mean(r["nmse"] for r in records),
                "raw_nmse": _mean(r["raw_nmse"] for r in records),
            }
        )
    return out


# ------------------------------------------------------------------------- means
def beyond_range(record: Mapping) -> bool:
    """Is this event valid although it exceeds the largest possible value?"""
    return record["status"] == "valid" and bool(record.get("beyond_range"))


def never_moves(record: Mapping) -> bool:
    """Is this event valid although every output only stays at its start?"""
    return record["status"] == "valid" and bool(record.get("constant"))


def summarize(records: Iterable[Mapping]) -> dict:
    """Coverage and error of one system for all events and for every stratum.

    ``undefined`` counts valid events without an error, because an output does not
    vary in the fitting events. ``valid_beyond_range`` counts valid events that exceed
    the largest possible value of an output; they are part of ``valid``.
    """
    records, out = list(records), {}
    for name, keep in STRATA.items():
        rows = [r for r in records if keep(r)]
        out[name] = {
            "requested": len(rows),
            **{s: sum(r["status"] == s for r in rows) for s in STATUS},
            "valid_beyond_range": sum(beyond_range(r) for r in rows),
            "undefined": sum(
                r["status"] == "valid" and r["nmse"] is None for r in rows
            ),
            "fallback": sum(r["fallback"] for r in rows),
            "nmse": _mean(r["nmse"] for r in rows),
            "raw_nmse": _mean(r["raw_nmse"] for r in rows),
            "median_nmse": ranked(median, (r["nmse"] for r in rows)),
            "worst_nmse": ranked(max, (r["nmse"] for r in rows)),
        }
    return out


def suite(records: Iterable[Mapping], families: Mapping[str, str]) -> dict:
    """Equal weight per system, then per equation family, for every stratum.

    A system without events in a stratum does not enter it. A system with an
    incomplete stratum withholds the mean of all, and counts as infinite in the median.
    A mean can rest on a few systems and events, so the median system and the worst
    event stand beside it.
    """
    grouped: dict[str, list] = {}
    for r in records:
        grouped.setdefault(r["system"], []).append(r)
    systems = {k: summarize(rows) for k, rows in grouped.items()}
    overall = {}
    for name in STRATA:
        rows = {k: v[name] for k, v in systems.items() if v[name]["requested"]}
        counts = ("requested", *STATUS, "valid_beyond_range", "undefined", "fallback")
        means = {}
        for key in ("nmse", "raw_nmse"):
            means[key] = _mean(v[key] for v in rows.values())
            groups: dict[str, list] = {}
            for k, v in rows.items():
                groups.setdefault(families[k], []).append(v[key])
            means[f"{key}_by_family"] = _mean(_mean(g) for g in groups.values())
        means["nmse_median_system"] = ranked(median, (v["nmse"] for v in rows.values()))
        means["worst_nmse"] = ranked(max, (v["worst_nmse"] for v in rows.values()))
        overall[name] = {
            "systems": len(rows),
            "complete_systems": sorted(
                k for k, v in rows.items() if v["nmse"] is not None
            ),
            **{c: sum(v[c] for v in rows.values()) for c in counts},
            **means,
        }
    return {"systems": systems, "suite": overall}


def _total(rows: Iterable[Mapping]) -> float | None:
    """Exact sum of the gains, or None if it is not a finite number."""
    try:
        total = fsum(r["gain"] for r in rows)
    except (OverflowError, ValueError):  # beyond the range, or infinities that cancel
        return None
    return total if isfinite(total) else None


def _equal(rows: list[Mapping], key: str) -> float | None:
    """Mean over systems of the mean over their events."""
    grouped: dict[str, list] = {}
    for r in rows:
        grouped.setdefault(r["system"], []).append(r[key])
    return _mean(_mean(v) for v in grouped.values())


def advantage(first: float, second: float) -> float:
    """How much lower the first error is than the second. Zero is a tie.

    Two infinite errors tie. So do two that differ by a millionth of the larger one.
    That is far below the accuracy that a forecast has to have.
    """
    if first == second:
        return 0.0
    found = second - first
    return 0.0 if abs(found) <= TIE * max(first, second) < inf else found


def paired(first: Iterable[Mapping], second: Iterable[Mapping], top: int = 3) -> dict:
    """Compare two methods on the events that both forecast validly.

    ``gain`` is the error of the second method minus that of the first, and
    ``total_gain`` its sum over all pairs: positive if the first method is better. A
    share is a part of that signed sum. A few extrapolations can carry most of it, so
    the largest contributions are always listed. The plain means weight every pair
    equally; the means by system weight systems equally, as the suite does, but still
    cover the common events only, and only the ``systems`` that have any. With an
    infinite error the total has no shares.
    """
    other = {(r["system"], r["event"]): r for r in second}
    rows, asked = [], 0
    for r in first:
        a, b = r["nmse"], other[r["system"], r["event"]]["nmse"]
        asked += 1
        if a is not None and b is not None:
            rows.append(r | {"other": b, "gain": advantage(a, b)})
    if asked != len(other):
        raise ValueError("the two methods answered different requests")
    total = _total(rows)

    def share(chosen):
        return _total(chosen) / total if total else None

    def describe(chosen):
        return {
            "pairs": len(chosen),
            "systems": len({r["system"] for r in chosen}),
            "first_mean": _mean(r["nmse"] for r in chosen),
            "second_mean": _mean(r["other"] for r in chosen),
            "first_mean_by_system": _equal(chosen, "nmse"),
            "second_mean_by_system": _equal(chosen, "other"),
            "first_better": sum(r["gain"] > 0 for r in chosen),
            "ties": sum(r["gain"] == 0 for r in chosen),
            "share_of_total_gain": share(chosen),
        }

    largest = sorted(rows, key=lambda r: -abs(r["gain"]))[:top]
    return {
        "requested": asked,
        "total_gain": total,
        "strata": {k: describe([r for r in rows if f(r)]) for k, f in STRATA.items()},
        "largest": [
            {
                "system": r["system"],
                "event": r["event"],
                "gain": r["gain"],
                "share_of_total_gain": share([r]),
                "start_outside": r["start_outside"],
                "command_outside": r["command_outside"],
            }
            for r in largest
        ],
    }
