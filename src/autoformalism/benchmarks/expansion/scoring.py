"""Shared scoring of withheld consequences and stated behaviours.

The definitions in :mod:`consequences` say what each design claims. This module
measures any claim the same way on a reference or on a forecast.

A forecast enters only through :mod:`submission`, which checks the event and its
matched control in full before any feature is measured. If either is not valid, every
component of the claim is a failure and stays in the denominator, whatever its shape
looks like. Three facts are kept apart for every component: whether the reference can
support the question, whether the forecast was valid, and how the two compare.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from autoformalism.benchmarks.expansion.events import Event, event_knots, segments
from autoformalism.benchmarks.expansion.holdout import REST
from autoformalism.benchmarks.expansion.submission import Submission
from autoformalism.benchmarks.expansion.systems import System

NEGLIGIBLE_SD = 0.05  # one measurement SD at the 5% noise level
TIE_SD = 0.01  # values this close to an extreme count as tied with it
RATIO = (0.5, 2.0)
CLOSE = (0.9, 1.1)  # a ratio in this range matches, also where both sizes are small
SHARE_GAP = 0.5  # largest gap between two returned shares that still agree
LEAST_GAIN = 0.9  # an error above this part of the yardstick is no improvement
RECOVERY_BAND_SD = 0.05
RECOVERY_DWELL_KNOTS = 100  # 10 template units
SCORED = ("match", "sign_only", "miss", "failure")
REFERENCE_STATUS = ("informative", "weak", "censored", "absent", "dependent")

RULE = (
    "A claim is scored only if the event and its control are valid in every channel: "
    "clock, numbers, declared start and value constraint. Otherwise it is a failure. "
    f"Outputs are judged in their own units, scaled by the clean training SD. A size "
    f"below {NEGLIGIBLE_SD} SD is negligible. A reference is informative only if it is "
    "complete and not negligible; weak, censored and absent references are listed and "
    "not scored. For an informative reference: an absent, negligible or oppositely "
    f"signed feature is a miss, unless it lies within {CLOSE[1] - 1:.0%} of the "
    "reference; a feature cut off by the window is sign only, or a match where only "
    "the sign is asked; otherwise "
    f"the ratio must lie in [{RATIO[0]}, {RATIO[1]}] for a match and is sign only "
    f"outside it. A returned share must also lie within {SHARE_GAP} of the true share; "
    "ending as far beyond the old level as the output was displaced is a miss. What "
    "has returned or declined at the end of a run is the least that holds throughout "
    "its last readings, so an output that keeps swinging has not returned. Values "
    f"within {TIE_SD} SD of an extreme tie with it, and its time is the middle of the "
    "tied stretch; an extreme reached at separate times has a size but no time. "
    f"Recovery is the last entry into the band of {RECOVERY_BAND_SD} SD after the "
    "extreme: any later excursion postpones it, and at least "
    f"{RECOVERY_DWELL_KNOTS} knots must remain. Every component is scored on its own. "
    "The response component compares RMS errors with the better of two forecasts that "
    "need no model: training curves scaled, shifted or extrapolated, and no response "
    f"at all. At most {RATIO[0]} of that error is a match, at most {LEAST_GAIN} of it "
    "is sign only, and anything else is a miss. The component is weak where the error "
    f"is below {NEGLIGIBLE_SD} SD."
)
RESPONSE = "response_vs_simple_control"
UNITS = ("output", "time", "fraction")
RULES = ("factor", "share", "sign", "holds")
AFTER = {"baseline", "direction", "segment"}
OPTIONS = {  # everything that a measurement reads; a misspelled option is an error
    "aftereffect_size": AFTER,
    "aftereffect_time": AFTER,
    "recovery_time": AFTER | {"band_sd", "dwell_knots"},
    "peak_delay": set(),
    "rise_after_release": set(),
    "initial_drop": {"knots"},
    "window_mean": {"window_knots", "baseline"},
    "unsteadiness": {"window_knots", "baseline", "drift_sd", "scatter_sd"},
    "second_peak_change": set(),
    "returned_fraction": {"knots", "tail_knots"},
    "decline_under_hold": {"knots", "tail_knots"},
}


def _whole(value: object, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _positive(value: object) -> bool:
    """A plain finite number above zero; an integer without end is none."""
    if not isinstance(value, int | float) or isinstance(value, bool):
        return False
    return 0 < value < 1e300


def _small(value: object) -> bool:
    """A limit in training SDs. Above one, almost every output would respect it."""
    return _positive(value) and value <= 1


def _range(value: object) -> bool:
    pair = isinstance(value, list | tuple) and len(value) == 2
    return pair and all(_whole(v, 0) for v in value) and value[0] < value[1]


LEAST_KNOTS = {  # fewer knots leave a statistic without a meaning
    "window_mean": 1,
    "unsteadiness": 3,  # a line and the scatter around it
    "initial_drop": 2,  # a start and a later knot
    "returned_fraction": 2,
    "decline_under_hold": 2,
}
HELD = ("returned_fraction", "decline_under_hold")  # read at the end of a held input
QUIET = {  # read after the input has returned
    "aftereffect_size",
    "aftereffect_time",
    "recovery_time",
    "rise_after_release",
}
QUIET_KNOTS = 3  # fewer knots after the return cannot show an extreme
NEEDED = {  # options without a default
    "initial_drop": {"knots"},
    "window_mean": {"window_knots"},
    "unsteadiness": {"window_knots", "drift_sd", "scatter_sd"},
    "returned_fraction": {"knots", "tail_knots"},
    "decline_under_hold": {"knots", "tail_knots"},
}
VALUES = {  # what each option may be
    "baseline": lambda v: v in ("pre_pulse", "zero", "control"),
    "direction": lambda v: v in ("below", "above"),
    "segment": lambda v: _whole(v, -1),
    "knots": lambda v: v is None or _whole(v, 1),  # None: to the end of the run
    "tail_knots": lambda v: _whole(v, 1),
    "dwell_knots": lambda v: _whole(v, 1),
    "window_knots": _range,
    "band_sd": _small,
    "drift_sd": _small,
    "scatter_sd": _small,
}


@dataclass(frozen=True)
class Component:
    """One separately scored statement inside a claim.

    ``negligible`` is a multiple of the training SD for outputs, template time units
    for times, and an absolute number for fractions.
    """

    key: str
    measure: str
    rule: str = "factor"  # one of RULES
    unit: str = "output"  # one of UNITS
    negligible: float = NEGLIGIBLE_SD
    options: Mapping = field(default_factory=dict)
    requires: str = ""

    def __post_init__(self):
        """An unknown word would otherwise be ignored and change an outcome."""
        if not all(isinstance(v, str) for v in (self.key, self.requires)):
            raise ValueError(f"component {self.key!r}: a name has to be a text")
        for name, value, known in (
            ("measure", self.measure, OPTIONS),
            ("rule", self.rule, RULES),
            ("unit", self.unit, UNITS),
        ):
            if value not in known:
                raise ValueError(f"component {self.key}: unknown {name} {value!r}")
        if unknown := sorted(set(self.options) - OPTIONS[self.measure]):
            raise ValueError(f"component {self.key}: unknown option {unknown[0]!r}")
        if missing := sorted(NEEDED.get(self.measure, set()) - set(self.options)):
            raise ValueError(f"component {self.key}: {missing[0]} is not given")
        for name, value in self.options.items():
            if not VALUES[name](value):
                raise ValueError(f"component {self.key}: {name} cannot be {value!r}")
        usable = _positive if self.unit == "time" else _small
        if not usable(self.negligible):
            raise ValueError(f"component {self.key}: its negligible size is not usable")


@dataclass(frozen=True)
class Claim:
    """A sentence, the held-out event that tests it and its scored components."""

    key: str
    sentence: str
    event: str
    output: str
    components: tuple[Component, ...]
    simple_control: Mapping = field(default_factory=dict)
    withheld: bool = True
    control: str = REST  # controls travel with the request
    note: str = ""

    def __post_init__(self):
        """Every component keeps its own name, so that none can hide another."""
        words = (self.key, self.sentence, self.event, self.output, self.control)
        if not all(isinstance(w, str) and w.strip() for w in words):
            raise ValueError("a claim needs a name, a sentence, two runs and an output")
        names = [c.key for c in self.components]
        if not names or len({*names, RESPONSE}) != len(names) + 1:
            raise ValueError(f"claim {self.key}: its components need distinct names")
        for i, c in enumerate(self.components):
            if c.requires and c.requires not in names[:i]:
                raise ValueError(f"claim {self.key}: {c.key} requires no earlier part")
        if not isinstance(self.withheld, bool):
            raise ValueError(f"claim {self.key}: withheld is either true or false")


@dataclass(frozen=True)
class Reading:
    """A measured feature. Censored: cut off by the window. Absent: does not occur."""

    value: float | None
    status: str = "complete"  # complete | censored | absent
    detail: str = ""


@dataclass(frozen=True)
class Trace:
    """Checked output arrays of one event and its control, with schedule landmarks."""

    time: np.ndarray
    event: np.ndarray
    control: np.ndarray
    segments: tuple[tuple[int, int], ...]  # knots where any input differs
    sd: float
    held: bool = False  # the inputs stay at one level from the onset to the end

    @property
    def onset(self) -> int:
        return self.segments[0][0]

    @property
    def before(self) -> float:
        """The run's own level at the last knot before its input changes."""
        return float(self.event[max(self.onset - 1, 0)])

    def quiet(self, segment: int = -1) -> tuple[int, int]:
        """Knots after a segment ends, up to the next input change or the horizon."""
        ends = self.segments[segment][1]
        later = [a for a, _ in self.segments if a >= ends]
        return ends, later[0] if later else len(self.time)


# ------------------------------------------------------------------ measurements
def _last_block(mask: np.ndarray) -> tuple[int, int]:
    """Last contiguous run of True values, as inclusive bounds."""
    b = int(np.flatnonzero(mask)[-1])
    gaps = np.flatnonzero(~mask[:b])
    return int(gaps[-1]) + 1 if len(gaps) else 0, b


Block = tuple[int, int]  # first and last knot of one tied stretch


def lowest(y: np.ndarray, start: int, stop: int, sd: float) -> tuple[Block, Reading]:
    """Lowest value in [start, stop) and the stretch of knots that reach it.

    All values within the tie tolerance count as reaching the extreme. If they lie at
    separate times, the last stretch is returned and decides whether the window cuts
    the extreme off. The position of the numerical minimum is never used, since
    rounding could move it along a flat stretch or to another excursion.
    """
    part = y[start:stop]
    if len(part) < 3:
        return (start, start), Reading(None, "absent", "window too short")
    value = float(part.min())
    near = part <= value + TIE_SD * sd
    a, b = _last_block(near)
    block = (start + a, start + b)
    if a == 0:
        return block, Reading(value, "absent", "no new extreme after the start")
    if b == len(part) - 1:
        return block, Reading(value, "censored", "extreme at the end of the window")
    detail = "tied at separate times" if near.sum() > b - a + 1 else ""
    return block, Reading(value, "complete", detail)


def highest(y: np.ndarray, start: int, stop: int, sd: float) -> tuple[Block, Reading]:
    block, r = lowest(-y, start, stop, sd)
    return block, Reading(None if r.value is None else -r.value, r.status, r.detail)


def _middle(time: np.ndarray, block: Block) -> float:
    return float(time[block[0]] + time[block[1]]) / 2


def _response(t: Trace, baseline: str) -> np.ndarray:
    if baseline == "pre_pulse":
        return t.event - t.before
    if baseline == "zero":
        return t.event
    if baseline == "control":
        return t.event - t.control
    raise ValueError(f"unknown baseline {baseline}")


def _aftereffect(t: Trace, o: Mapping) -> tuple[np.ndarray, int, int, Block, Reading]:
    """Extreme of the response in the quiet interval after the input has returned."""
    y = _response(t, o.get("baseline", "pre_pulse"))
    start, stop = t.quiet(o.get("segment", -1))
    find = highest if o.get("direction", "below") == "above" else lowest
    return y, start, stop, *find(y, start, stop, t.sd)


def aftereffect_size(t: Trace, o: Mapping) -> Reading:
    """Extreme after the input has returned, against the declared baseline."""
    return _aftereffect(t, o)[-1]


def aftereffect_time(t: Trace, o: Mapping) -> Reading:
    """Time from the return of the input to the middle of that extreme."""
    _, start, _, block, r = _aftereffect(t, o)
    if r.value is None:
        return r
    value = _middle(t.time, block) - float(t.time[start])
    if r.status == "complete" and r.detail:
        return Reading(value, "absent", r.detail)
    return Reading(value, r.status, r.detail)


def recovery_time(t: Trace, o: Mapping) -> Reading:
    """Time of the last entry into the band after the extreme.

    Recovery is anchored at the end of the quiet interval, not at an excursion: from
    this knot on the output never leaves the band again, and at least the dwell time
    is left to see that. A second excursion therefore postpones recovery whether or
    not it is exactly as deep as the first.
    """
    y, start, stop, (k, _), r = _aftereffect(t, o)
    if r.value is None:
        return r
    band = o.get("band_sd", RECOVERY_BAND_SD) * t.sd
    dwell = o.get("dwell_knots", RECOVERY_DWELL_KNOTS)
    outside = np.flatnonzero(np.abs(y[k:stop]) > band)
    j = k + (int(outside[-1]) + 1 if len(outside) else 0)
    if j >= stop:
        return Reading(None, "absent", "outside the band at the end")
    value = float(t.time[j] - t.time[start])
    if j + dwell >= stop:
        return Reading(value, "censored", "horizon ends too early")
    return Reading(value)


def peak_delay(t: Trace, o: Mapping) -> Reading:
    """Delay of the event's highest value relative to its control's."""
    a, event = highest(t.event, 0, len(t.time), t.sd)
    b, control = highest(t.control, 0, len(t.time), t.sd)
    for name, r in (("event", event), ("control", control)):
        if r.status == "absent":
            return Reading(None, "absent", f"no {name} peak after the start")
        if r.detail and r.status == "complete":
            return Reading(None, "absent", f"{name} peak {r.detail}")
    if control.status == "censored":
        return Reading(None, "absent", "control peak at the end of the horizon")
    delay = _middle(t.time, a) - _middle(t.time, b)
    return Reading(delay, event.status, event.detail)


def rise_after_release(t: Trace, o: Mapping) -> Reading:
    """Highest value after the input returned, minus the value when it returned."""
    start, stop = t.quiet()
    part = t.event[start:stop]
    k = int(np.argmax(part))
    late = bool(part[-1] >= part[k] - TIE_SD * t.sd)
    status = "censored" if late and k > 0 else "complete"
    return Reading(float(part[k] - part[0]), status)


def _search_end(t: Trace, o: Mapping) -> int:
    """First knot after a search that starts at the onset. None means: all the rest."""
    return len(t.time) if o["knots"] is None else t.onset + o["knots"]


def initial_drop(t: Trace, o: Mapping) -> Reading:
    """Lowest value soon after the input changes, against the pre-stimulus level."""
    stop = _search_end(t, o)
    return lowest(t.event - t.before, max(t.onset - 1, 0), stop, t.sd)[1]


def _window(t: Trace, o: Mapping) -> np.ndarray:
    a, b = o["window_knots"]
    y = _response(t, o.get("baseline", "pre_pulse"))
    return y[a:b]


def window_mean(t: Trace, o: Mapping) -> Reading:
    """Mean response inside a fixed window."""
    return Reading(float(_window(t, o).mean()))


def unsteadiness(t: Trace, o: Mapping) -> Reading:
    """Largest of the drift and scatter in a window, each over its own limit.

    A value of at most one means that the fitted line moves by no more than
    ``drift_sd`` across the window and that readings scatter around it by no more
    than ``scatter_sd``, both in training SDs.
    """
    y = _window(t, o)
    x = np.linspace(-0.5, 0.5, len(y))
    drift = float(x @ y / (x @ x))
    scatter = float(np.std(y - y.mean() - drift * x))
    value = max(abs(drift) / (o["drift_sd"] * t.sd), scatter / (o["scatter_sd"] * t.sd))
    moved = round(drift / t.sd, 4) + 0.0  # and never -0.0000, by rounding alone
    detail = f"drift {moved:+.4f} SD, scatter {scatter / t.sd:.4f} SD"
    return Reading(value, "complete", detail)


def _crest(y: np.ndarray, start: int, stop: int, sd: float) -> float | None:
    """Highest value of [start, stop) if the output clearly rises to it.

    An output that only falls has its highest value at the start of the window; that
    is no peak.
    """
    k = start + int(np.argmax(y[start:stop]))
    rose = k > start and y[k] - y[max(start - 1, 0)] >= NEGLIGIBLE_SD * sd
    return float(y[k]) if rose else None


def second_peak_change(t: Trace, o: Mapping) -> Reading:
    """Peak during the second pulse minus the peak during the first."""
    if len(t.segments) != 2:
        return Reading(None, "absent", "needs two pulses")
    y = t.event - t.before
    first, second = (_crest(y, a, b + 1, t.sd) for a, b in t.segments)
    if first is None or second is None:
        return Reading(None, "absent", "no peak during a pulse")
    return Reading(second - first)


def farthest(values: np.ndarray) -> float:
    """The value of the largest size.

    At the end of a run it is the least favourable reading of a return. A mean would
    call an output that swings around its old level returned.
    """
    return float(values[int(np.argmax(np.abs(values)))])


def returned_fraction(t: Trace, o: Mapping) -> Reading:
    """Share of the initial drop that stays undone through the end of a held input."""
    drop = initial_drop(t, o)
    if drop.value is None or drop.value >= -NEGLIGIBLE_SD * t.sd:
        return Reading(None, "absent", "no initial response to return from")
    late = farthest((t.event - t.before)[-o["tail_knots"] :])
    return Reading(1.0 - late / drop.value)


def decline_under_hold(t: Trace, o: Mapping) -> Reading:
    """Fall from the early maximum to the highest late value of a held input."""
    y = t.event - t.before
    crest = _crest(y, t.onset, _search_end(t, o), t.sd)
    if crest is None:
        return Reading(None, "absent", "no rise to decline from")
    return Reading(crest - float(y[-o["tail_knots"] :].max()))


MEASURES = {
    f.__name__: f
    for f in (
        aftereffect_size,
        aftereffect_time,
        recovery_time,
        peak_delay,
        rise_after_release,
        initial_drop,
        window_mean,
        unsteadiness,
        second_peak_change,
        returned_fraction,
        decline_under_hold,
    )
}


def misfit(c: Component, t: Trace) -> str:
    """Why this schedule cannot give the reading that a component names, or nothing.

    Python shortens a slice that leaves its array without a word. A window beyond the
    clock would then be read as another window, and its reference would still look
    informative. Every window therefore has to lie inside the run, after the input has
    changed, and to hold enough knots for its statistic.
    """
    end, o = len(t.time), c.options
    if not t.segments:
        return "the event and its control have the same inputs"
    if not -len(t.segments) <= o.get("segment", -1) < len(t.segments):
        return f"the schedule has no input change number {o['segment']}"
    if "window_knots" in o:
        a, b = o["window_knots"]
        if b > end:
            return f"its window ends at knot {b} of a run with {end} knots"
        if a < t.onset:
            return f"its window starts at knot {a}, before the input changes"
        if b - a < LEAST_KNOTS[c.measure]:
            return f"its window of {b - a} knots is too short"
    if "knots" in o:
        stop = _search_end(t, o)
        if stop > end:
            return f"its search ends at knot {stop} of a run with {end} knots"
        if stop - t.onset < LEAST_KNOTS[c.measure]:
            return "its search is too short"
    if "tail_knots" in o:
        first = end - o["tail_knots"]
        least = _search_end(t, o) if c.measure == "decline_under_hold" else t.onset + 1
        if first < least:
            return f"its last {o['tail_knots']} knots start before knot {least}"
    if c.measure in HELD and not (t.held and t.segments[-1][1] == end):
        return "the input is not held at one level to the end of the run"
    if c.measure in QUIET:
        start, stop = t.quiet(o.get("segment", -1))
        if stop - start < QUIET_KNOTS:
            return "the input does not return, or not for long enough"
    return ""


def is_held(inputs: np.ndarray, onset: int) -> bool:
    """Do all inputs, one per row, keep the level that they have at the onset?"""
    return bool(np.all(inputs[:, onset:] == inputs[:, onset : onset + 1]))


# ----------------------------------------------------------- reference and forecast
def reference_trace(
    system: System, claim: Claim, rows: list[Event], values: Mapping, time, sd: float
) -> Trace:
    """Trace from clean simulated arrays; ``values`` maps event ids to the output."""
    lookup = {e.event_id: e for e in rows}
    event, control = lookup[claim.event], lookup[claim.control]
    changed = tuple(segments(system, event, control))
    return Trace(
        np.asarray(time, float),
        np.asarray(values[claim.event], float),
        np.asarray(values[claim.control], float),
        changed,
        sd,
        bool(changed) and is_held(event_knots(system, event), changed[0][0]),
    )


def forecast_trace(
    claim: Claim, reference: Trace, submission: Submission
) -> tuple[Trace | None, str]:
    """Trace of a checked forecast. No reference output is ever copied into it.

    Both runs must be valid in every requested channel, not only in the claim's own.
    """
    if not isinstance(submission, Submission):
        raise TypeError("check the submission before scoring it")
    pair = [submission.events[i] for i in (claim.event, claim.control)]
    problems = [
        f"{name}: {f.reason}"
        for name, f in zip(("event", "control"), pair, strict=True)
        if not f.valid
    ]
    if problems:
        return None, "; ".join(problems)
    if any(not np.array_equal(f.time, reference.time) for f in pair):
        raise ValueError("the submission was checked against another clock")
    arrays = [f.targets[claim.output] for f in pair]
    return Trace(reference.time, *arrays, reference.segments, reference.sd), ""


# ------------------------------------------------------------------------ scoring
def threshold(component: Component, trace: Trace, scale: float) -> float:
    """Negligible size of a component in its own physical unit."""
    if component.unit == "output":
        return component.negligible * trace.sd
    if component.unit == "time":
        return component.negligible * scale
    return component.negligible


def _missing(component: Component, reading: Reading) -> bool:
    """Is there nothing to judge?

    A sign needs a value only: an output that is already below its baseline when the
    input returns satisfies "is below its baseline", although no new extreme follows.
    """
    if reading.value is None or not np.isfinite(reading.value):
        return True
    return reading.status == "absent" and component.rule != "sign"


def reference_status(component: Component, reading: Reading, limit: float) -> str:
    """Can the reference support this question at all?"""
    if component.rule == "holds":
        held = reading.value is not None and reading.value <= 1.0
        return "informative" if held else "absent"
    if _missing(component, reading):
        return "absent"
    if abs(reading.value) < limit:
        return "weak"
    if reading.status == "censored" and component.rule != "sign":
        return "censored"
    return "informative"


def size_outcome(value: float, reference: float, limit: float, share: bool) -> str:
    """Compare two sizes, or two returned shares, of which the second is not weak.

    A share of one is a full return and a share of two ends as far beyond the old
    level as the output was displaced. A factor of two alone would accept that. A
    reference just above the limit must not turn a nearly exact value into a miss.
    """
    if CLOSE[0] <= value / reference <= CLOSE[1]:
        return "match"
    if abs(value) < limit or np.sign(value) != np.sign(reference):
        return "miss"
    if share and value > 2 - limit:
        return "miss"
    close = RATIO[0] <= value / reference <= RATIO[1]
    if share:
        close = close and abs(value - reference) <= SHARE_GAP
    return "match" if close else "sign_only"


def outcome(
    component: Component, reference: Reading, forecast: Reading, limit: float
) -> str:
    """Compare two readings for an informative reference. The order of tests matters."""
    if _missing(component, forecast):
        return "miss"
    p = forecast.value
    if component.rule == "holds":
        return "match" if p <= 1.0 else "miss"
    found = size_outcome(p, reference.value, limit, component.rule == "share")
    if component.rule == "sign":
        return "miss" if found == "miss" else "match"
    if forecast.status == "censored" and found == "match":
        return "sign_only"
    return found


def response_outcome(error: float, yardstick: float) -> str:
    """A clear, a partial or no improvement over a forecast that needs no model."""
    if not error <= LEAST_GAIN * yardstick:  # also true for an error that is no number
        return "miss"
    return "match" if error <= RATIO[0] * yardstick else "sign_only"


def response_error(reference: Trace, values: np.ndarray) -> float:
    """RMS error of a run's own response after onset, in output units.

    Each run is measured from its own level before the input changed, so an error in
    the resting level does not count as an error in the response.
    """
    a = reference.onset
    truth = (reference.event - reference.before)[a:]
    own = (values - values[max(a - 1, 0)])[a:]
    return float(np.sqrt(np.mean((own - truth) ** 2)))


def describe(
    claim: Claim, reference: Trace, simple: np.ndarray, scale: float
) -> list[dict]:
    """What the reference supports, one record per component. No forecast enters.

    ``simple`` is the simple control's output for the claim's event. Where a constant
    output comes closer to the truth, that is the yardstick instead, so that staying
    still never earns credit. A component that does not fit the schedule is refused
    before anything is read, so it can never be locked.
    """
    for c in claim.components:
        if problem := misfit(c, reference):
            raise ValueError(f"component {c.key}: {problem}")
    common = {"claim": claim.key, "withheld": claim.withheld}
    rows: dict[str, dict] = {}
    for c in claim.components:
        limit = threshold(c, reference, scale)
        r = MEASURES[c.measure](reference, c.options)
        status = reference_status(c, r, limit)
        if c.requires and rows[c.requires]["reference_status"] != "informative":
            status = "dependent"
        rows[c.key] = common | {
            "component": c.key,
            "rule": c.rule,
            "unit": c.unit,
            "negligible": limit,
            "reference": r.value,
            "reference_detail": r.detail,
            "reference_status": status,
        }
    limit = NEGLIGIBLE_SD * reference.sd
    error, still = (
        response_error(reference, y) for y in (simple, np.zeros(len(reference.time)))
    )
    detail = "RMS error of the simple control"
    if still < error:
        error, detail = still, "RMS error of a constant output"
    rows[RESPONSE] = common | {
        "component": RESPONSE,
        "rule": "smaller_error",
        "unit": "output",
        "negligible": limit,
        "reference": error,
        "reference_detail": detail,
        "reference_status": "informative" if error >= limit else "weak",
    }
    return list(rows.values())


def score(
    claim: Claim,
    reference: Trace,
    submission: Submission,
    simple: np.ndarray,
    scale: float,
) -> list[dict]:
    """Add the forecast's reading and outcome to every reference record."""
    trace, problem = forecast_trace(claim, reference, submission)
    pair = [submission.events[i] for i in (claim.event, claim.control)]
    level = None if trace is None else (trace.before - reference.before) / reference.sd
    lookup = {c.key: c for c in claim.components}
    rows: dict[str, dict] = {}
    for row in describe(claim, reference, simple, scale):
        c = lookup.get(row["component"])
        with np.errstate(over="ignore", invalid="ignore"):  # huge values are misses
            if trace is None:
                p = None
            elif c is None:
                p = Reading(response_error(reference, trace.event))
            else:
                p = MEASURES[c.measure](trace, c.options)
        if row["reference_status"] != "informative":
            result = "not_scored"
        elif p is None:
            result = "failure"
        elif c is None:
            result = response_outcome(p.value, row["reference"])
        elif c.requires and rows[c.requires]["outcome"] == "miss":
            result = "miss"
        else:
            result = outcome(c, Reading(row["reference"]), p, row["negligible"])
        rows[row["component"]] = row | {
            "forecast": p.value if p else None,
            "forecast_status": p.status if p else "invalid",
            "forecast_detail": p.detail if p else problem,
            "forecast_level_error_sd": level,  # features use the run's own level
            "forecast_from_fallback": any(f.fallback for f in pair),
            "outcome": result,
        }
    return list(rows.values())


def tally(records: Iterable[Mapping]) -> dict:
    """Counts with a denominator fixed by the design. Nothing can drop out."""
    records = list(records)
    counts = dict.fromkeys(REFERENCE_STATUS + SCORED, 0)
    for r in records:
        counts[r["reference_status"]] += 1
        if r["outcome"] in SCORED:
            counts[r["outcome"]] += 1
    counts["planned"] = len(records)
    counts["invalid_forecasts"] = sum(
        r["forecast_status"] == "invalid" for r in records
    )
    counts["from_fallback"] = sum(r["forecast_from_fallback"] for r in records)
    if (
        sum(counts[k] for k in SCORED) != counts["informative"]
        or sum(counts[k] for k in REFERENCE_STATUS) != counts["planned"]
    ):
        raise ValueError("scored components do not add up to the design")
    return counts
