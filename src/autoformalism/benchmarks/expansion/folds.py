"""Internal halves of the training events, and what each half can still support.

A half that fits a model must also contain the comparisons that the clause needs.
``audit`` lists them from public rows alone: pairs that differ in one input history,
pairs whose inputs agree again, pairs that differ in one start, and complete
two-input factorial designs. It also lists the omitted events that ask for a start or
a command level outside the range of the fitting events.

``grouped`` is a prespecified pair of halves chosen from the schedules only. The
undisturbed run is fitted in both and never scored, because nearly every contrast
needs it. Every other event is omitted exactly once.

Two counts must not be confused. A **planned comparison** is a training event with its
matched control, 15 per system. A **named contrast** of :mod:`clauses` can need two or
three particular runs, 25 in all. ``readable`` says how a half can read each of them.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.expansion.accuracy import Reach
from autoformalism.benchmarks.expansion.clauses import CONTRASTS, MEASURES, Contrast
from autoformalism.benchmarks.expansion.events import (
    differing,
    event_knots,
    training,
)
from autoformalism.benchmarks.expansion.systems import System

PROTOCOL = "expansion-grouped-halves-1"
PROJECT = Path(__file__).resolve().parents[4]  # not the current folder
REGISTERED = PROJECT / "configs/phase_c_expansion_grouped_halves.json"
ANCHOR = "train_zero"
RETURN_KNOTS = 2  # inputs that agree on at least this many final knots have returned
FIRST_HALF = {  # design names without "train_"; the second half takes the rest
    "one input": (
        "pulse_m1",
        "pulse_p0p5",
        "step_p1",
        "sine_p8",
        "sine_p32",
        "multi_pulse_a",
        "initial_output_a",
        "early_reduction",  # A8 has command changes instead of start shifts
    ),
    # The whole left factorial; the right one is in the second half. The remaining
    # events were placed by an exhaustive search over schedules: no other choice leaves
    # fewer command levels outside a fitting range, or then more matched input pairs in
    # the half that has fewer of them.
    "two inputs": (
        "right_step_p1",
        "left_pulse_p1",
        "left_pulse_on_right_step",
        "both_step_p0p5",
        "left_sine_p16",
        "right_sine_p32",
        "initial_output_a",
    ),
    "chemotaxis": (
        "step_2",
        "step_20",
        "pulse_50_for_60s",
        "two_pulses_20",
        "ramp_up_r0p004",
        "ramp_down_r0p006",
        "sine_nu0p01",
    ),
}


def alternating(events: Sequence[str]) -> dict[str, list[str]]:
    """Fitting events of the two halves that alternate in the delivered order."""
    return {"A": list(events[::2]), "B": list(events[1::2])}


def grouped(system: System) -> dict[str, list[str]]:
    """Fitting events of the two prespecified halves, under design names."""
    kind = (
        system.key
        if system.key in FIRST_HALF
        else "two inputs"
        if len(system.inputs) == 2
        else "one input"
    )
    names = [e.event_id for e in training(system)]
    first = [n for n in names if n.removeprefix("train_") in FIRST_HALF[kind]]
    second = [n for n in names if n not in first and n != ANCHOR]
    return {"A": [ANCHOR, *first], "B": [ANCHOR, *second]}


# ---------------------------------------------------------------- named contrasts
@dataclass(frozen=True)
class Reading:
    """How one fitting half can read one named contrast."""

    named: str
    status: str  # complete | same history | start against rest | missing
    contrast: Contrast | None  # the comparison that the half really holds


def _runs(contrast: Contrast) -> list[str]:
    later = contrast.options.get("later")
    return [contrast.event, contrast.control, *([later] if later else [])]


def _last_knots(system: System, contrast: Contrast) -> dict[str, int] | None:
    """Last knot that the reading uses of every run, or None if it uses whole runs."""
    window = MEASURES[contrast.measure].window
    if window is None:
        return None
    knots = {e.event_id: event_knots(system, e) for e in training(system)}
    rest = knots[f"train_{contrast.control}"]
    ends = {
        name: differing(knots[f"train_{name}"], rest)[0][0] + window
        for name in _runs(contrast)
        if name != contrast.control
    }
    return ends | {contrast.control: max(ends.values())}


def _same_history(system: System, name: str, until: int) -> list[str]:
    """Training events with the same starts and the same inputs up to a knot."""
    events = training(system)
    first = next(e for e in events if e.event_id == f"train_{name}")
    knots = event_knots(system, first)[:, : until + 1]
    return [
        e.event_id.removeprefix("train_")
        for e in events
        if dict(e.shift) == dict(first.shift)
        and np.array_equal(event_knots(system, e)[:, : until + 1], knots)
    ]


def _held(system: System, contrast: Contrast, fit: Collection[str]) -> Contrast | None:
    """The contrast with its own runs, or with stand-ins that share their history."""
    ends, chosen = _last_knots(system, contrast), {}
    for name in _runs(contrast):
        same = _same_history(system, name, ends[name]) if ends else []
        found = [n for n in (name, *same) if f"train_{n}" in fit]
        if not found:
            return None
        chosen[name] = found[0]
    options = dict(contrast.options)
    if "later" in options:
        options["later"] = chosen[options["later"]]
    return replace(
        contrast,
        event=chosen[contrast.event],
        control=chosen[contrast.control],
        options=options,
    )


def _against_rest(
    system: System, contrast: Contrast, fit: Collection[str]
) -> Contrast | None:
    """One of two shifted starts against the undisturbed run, under equal inputs."""
    shifted = {e.event_id for e in training(system) if e.shift}
    pair = [f"train_{n}" for n in (contrast.event, contrast.control)]
    held = [n for n in pair if n in fit]
    if not set(pair) <= shifted or len(held) != 1 or ANCHOR not in fit:
        return None
    return Contrast(
        f"{contrast.key}_against_rest",
        "equal inputs, one shifted start: the run crosses the undisturbed one",
        held[0].removeprefix("train_"),
        ANCHOR.removeprefix("train_"),
        contrast.output,
        contrast.measure,
    )


def readable(system: System, fit: Collection[str]) -> list[Reading]:
    """How a fitting half can read every named contrast, from the design alone.

    * ``complete``: the half holds every run that the contrast names.
    * ``same history``: the reading ends at a known knot, and a missing run is replaced
      by a fitting event with the same starts and the same inputs up to that knot. The
      data and every causal model give both runs the same reading. Readings that use
      the whole run have no such replacement.
    * ``start against rest``: the contrast compares two shifted starts under equal
      inputs, and the half holds only one of them. That run is compared with the
      undisturbed one, which has the same inputs. This is another and smaller contrast,
      so it has its own name and never counts as the named one.
    * ``missing``: none of these.

    ``fit`` holds design names; public names of the packet are refused.
    """
    out, known = [], {e.event_id for e in training(system)}
    if not set(fit) <= known:
        raise ValueError("the fitting events need their design names")
    for c in CONTRASTS[system.key]:
        if (held := _held(system, c, fit)) is not None:
            status = "complete" if held == c else "same history"
        elif (held := _against_rest(system, c, fit)) is not None:
            status = "start against rest"
        else:
            status = "missing"
        out.append(Reading(c.key, status, held))
    return out


# -------------------------------------------------------------------- comparisons
def _histories(row: Mapping) -> tuple[dict, dict]:
    """Starts and input histories in one channel order, whatever the file's order.

    Adding zero turns a negative zero into zero, so equal levels have equal bytes.
    """
    starts = {k: float(row["targets"][k][0]) + 0.0 for k in sorted(row["targets"])}
    inputs = row["external_inputs"]
    return starts, {k: np.asarray(inputs[k], float) + 0.0 for k in sorted(inputs)}


def _same_channels(rows: Sequence[Mapping]) -> None:
    """Runs can only be compared if all of them hold the same channels."""
    if (
        len({(*sorted(r["targets"]), "", *sorted(r["external_inputs"])) for r in rows})
        > 1
    ):
        raise ValueError("the training events hold different channels")


def pairs(rows: Sequence[Mapping]) -> list[dict]:
    """All pairs of runs that differ in exactly one start or one input history."""
    _same_channels(rows)
    out = []
    data = [(r["trajectory_id"], *_histories(r)) for r in rows]
    for (a, start_a, input_a), (b, start_b, input_b) in combinations(data, 2):
        starts = [k for k in start_a if start_a[k] != start_b[k]]
        inputs = [k for k in input_a if not np.array_equal(input_a[k], input_b[k])]
        if len(starts) + len(inputs) != 1:
            continue
        source, returned = (*starts, *inputs)[0], False
        if inputs:
            last = int(np.flatnonzero(input_a[source] != input_b[source])[-1])
            returned = len(input_a[source]) - 1 - last >= RETURN_KNOTS
        kind = "start" if starts else "input"
        out.append(
            {"pair": (a, b), "kind": kind, "source": source, "returned": returned}
        )
    return out


def factorials(rows: Sequence[Mapping]) -> list[tuple[str, ...]]:
    """Complete 2 x 2 designs: two histories of each input at one set of starts."""
    _same_channels(rows)
    cells: dict[tuple, dict] = {}
    for r in rows:
        starts, inputs = _histories(r)
        if len(inputs) == 2:
            key = tuple(v.tobytes() for v in inputs.values())
            cells.setdefault(tuple(starts.values()), {})[key] = r["trajectory_id"]
    found = []
    for group in cells.values():
        first, second = (
            sorted({k[i] for k in group}, key=[k[i] for k in group].index)
            for i in (0, 1)
        )
        for a, b in product(combinations(first, 2), combinations(second, 2)):
            corners = list(product(a, b))
            if all(c in group for c in corners):
                found.append(tuple(sorted(group[c] for c in corners)))
    return found


def disjoint(edges: Iterable[tuple[str, str]]) -> int:
    """Largest number of pairs that share no run. Overlapping pairs share readings."""
    edges = list(edges)
    nodes = sorted({n for e in edges for n in e})
    links = {n: {b if a == n else a for a, b in edges if n in (a, b)} for n in nodes}

    @cache
    def best(rest: tuple[str, ...]) -> int:
        if len(rest) < 2:
            return 0
        head, tail = rest[0], rest[1:]
        return max(
            best(tail),
            *(
                1 + best(tuple(n for n in tail if n != m))
                for m in tail
                if m in links[head]
            ),
            0,
        )

    return best(tuple(nodes))


def audit(
    rows: Sequence[Mapping], fit: Iterable[str], controls: Mapping[str, str] = {}
) -> dict:
    """What one half keeps for fitting and what its omitted events ask for.

    ``controls`` maps an event to its planned control, if the design is at hand.
    """
    fit = set(fit)
    names = {r["trajectory_id"] for r in rows}
    if not fit <= names or len(fit) < 2:
        raise ValueError("the fitting events must be training events")
    kept = [r for r in rows if r["trajectory_id"] in fit]
    omitted = [r for r in rows if r["trajectory_id"] not in fit]
    found = pairs(kept)
    inputs = [p for p in found if p["kind"] == "input"]
    returned = [p["pair"] for p in inputs if p["returned"]]
    limits = Reach.from_rows(kept)
    outside = {}
    for r in omitted:
        starts, histories = _histories(r)
        outside[r["trajectory_id"]] = limits.outside(
            {"initial": starts, "inputs": histories}
        )
    return {
        "fitting_events": len(kept),
        "start_levels": len({tuple(_histories(r)[0].values()) for r in kept}),
        "planned_comparisons": sum(a in fit and b in fit for a, b in controls.items()),
        "input_pairs": len(inputs),
        "returned_pairs": len(returned),
        "disjoint_returned_pairs": disjoint(returned),
        "start_pairs": sum(p["kind"] == "start" for p in found),
        "factorials": factorials(kept),
        "omitted_events": len(omitted),
        "start_outside": sorted(k for k, v in outside.items() if v["start"]),
        "command_outside": sorted(k for k, v in outside.items() if v["command"]),
    }
