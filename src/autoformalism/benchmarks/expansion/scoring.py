"""Shared scoring of withheld consequences and stated behaviours.

The definitions in :mod:`consequences` say what each design claims. This module
measures any claim the same way on a reference or on a forecast.

A forecast enters only as finite arrays on the exact clock of the event and of its
matched control. Anything else is an invalid forecast: it can never fall back to
the reference, and it stays in the denominator as a failure. Three facts are kept
apart for every component: whether the reference can support the question, whether
the forecast was usable, and how the two compare.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from autoformalism.benchmarks.expansion.events import Event, segments
from autoformalism.benchmarks.expansion.holdout import REST
from autoformalism.benchmarks.expansion.systems import System

NEGLIGIBLE_SD = 0.05  # one measurement SD at the 5% noise level
TIE_SD = 0.01  # values this close to an extreme count as tied with it
RATIO = (0.5, 2.0)
RECOVERY_BAND_SD = 0.05
RECOVERY_DWELL_KNOTS = 100  # 10 template units
SCORED = ("match", "sign_only", "miss", "failure")
REFERENCE_STATUS = ("informative", "weak", "censored", "absent", "dependent")

RULE = (
    f"Outputs are judged in their own units, scaled by the clean training SD. A size "
    f"below {NEGLIGIBLE_SD} SD is negligible. A reference is informative only if it is "
    "complete and not negligible; weak, censored and absent references are listed and "
    "not scored. For an informative reference: an invalid forecast is a failure; an "
    "absent, negligible or opposite-signed feature is a miss; a feature cut off by the "
    f"window is sign only; otherwise the ratio must lie in [{RATIO[0]}, {RATIO[1]}] "
    "for a match and is sign only outside it. Every component is scored on its own. "
    "The response component compares RMS errors with a control that only scales, "
    f"shifts or extrapolates training curves: at most {RATIO[0]} of its error is a "
    "match, any other improvement is sign only, and no improvement is a miss. It is "
    f"weak where that control is already within {NEGLIGIBLE_SD} SD of the truth."
)
RESPONSE = "response_vs_simple_control"


@dataclass(frozen=True)
class Component:
    """One separately scored statement inside a claim.

    ``negligible`` is a multiple of the training SD for outputs, template time units
    for times, and an absolute number for fractions.
    """

    key: str
    measure: str
    rule: str = "factor"  # factor | sign | holds
    unit: str = "output"  # output | time | fraction
    negligible: float = NEGLIGIBLE_SD
    options: Mapping = field(default_factory=dict)
    requires: str = ""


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
def _block(mask: np.ndarray, k: int) -> tuple[int, int]:
    """Contiguous run of True values around index k, as inclusive bounds."""
    a = b = k
    while a > 0 and mask[a - 1]:
        a -= 1
    while b < len(mask) - 1 and mask[b + 1]:
        b += 1
    return a, b


def lowest(y: np.ndarray, start: int, stop: int, sd: float) -> tuple[int, Reading]:
    """Lowest value in [start, stop), with explicit boundary and tie handling."""
    part = y[start:stop]
    if len(part) < 3:
        return start, Reading(None, "absent", "window too short")
    k = int(np.argmin(part))
    near = part <= part[k] + TIE_SD * sd
    a, b = _block(near, k)
    value = float(part[k])
    if a == 0:
        return start + k, Reading(value, "absent", "no new extreme after the start")
    if b == len(part) - 1:
        return start + k, Reading(value, "censored", "extreme at the end of the window")
    detail = "tied at separate times" if near.sum() > b - a + 1 else ""
    return start + k, Reading(value, "complete", detail)


def highest(y: np.ndarray, start: int, stop: int, sd: float) -> tuple[int, Reading]:
    k, r = lowest(-y, start, stop, sd)
    return k, Reading(None if r.value is None else -r.value, r.status, r.detail)


def _response(t: Trace, baseline: str) -> np.ndarray:
    if baseline == "pre_pulse":
        return t.event - t.before
    if baseline == "zero":
        return t.event
    if baseline == "control":
        return t.event - t.control
    raise ValueError(f"unknown baseline {baseline}")


def _aftereffect(t: Trace, o: Mapping) -> tuple[np.ndarray, int, int, int, Reading]:
    """Extreme of the response in the quiet interval after the input has returned."""
    y = _response(t, o.get("baseline", "pre_pulse"))
    start, stop = t.quiet(o.get("segment", -1))
    find = highest if o.get("direction", "below") == "above" else lowest
    k, r = find(y, start, stop, t.sd)
    return y, start, stop, k, r


def aftereffect_size(t: Trace, o: Mapping) -> Reading:
    """Extreme after the input has returned, against the declared baseline."""
    return _aftereffect(t, o)[-1]


def aftereffect_time(t: Trace, o: Mapping) -> Reading:
    """Time from the return of the input to that extreme."""
    _, start, _, k, r = _aftereffect(t, o)
    if r.value is None:
        return r
    value = float(t.time[k] - t.time[start])
    if r.status == "complete" and r.detail:
        return Reading(value, "absent", r.detail)
    return Reading(value, r.status, r.detail)


def recovery_time(t: Trace, o: Mapping) -> Reading:
    """Time until the output stays inside the band for the dwell time afterwards."""
    y, start, stop, k, r = _aftereffect(t, o)
    if r.value is None:
        return r
    band = o.get("band_sd", RECOVERY_BAND_SD) * t.sd
    dwell = o.get("dwell_knots", RECOVERY_DWELL_KNOTS)
    inside = np.abs(y[:stop]) <= band
    outside = np.flatnonzero(~inside[k:])
    for j in (k, *(k + outside + 1)):
        if j + dwell < stop and inside[j : j + dwell + 1].all():
            return Reading(float(t.time[j] - t.time[start]))
    if inside[-1]:
        last = k + (int(outside[-1]) + 1 if len(outside) else 0)
        return Reading(
            float(t.time[last] - t.time[start]), "censored", "horizon ends too early"
        )
    return Reading(None, "absent", "does not stay inside the band")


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
    return Reading(float(t.time[a] - t.time[b]), event.status, event.detail)


def rise_after_release(t: Trace, o: Mapping) -> Reading:
    """Highest value after the input returned, minus the value when it returned."""
    start, stop = t.quiet()
    part = t.event[start:stop]
    k = int(np.argmax(part))
    late = _block(part >= part[k] - TIE_SD * t.sd, k)[1] == len(part) - 1
    status = "censored" if late and k > 0 else "complete"
    return Reading(float(part[k] - part[0]), status)


def initial_drop(t: Trace, o: Mapping) -> Reading:
    """Lowest value soon after the input changes, against the pre-stimulus level."""
    stop = min(t.onset + o["knots"], len(t.time))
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
    detail = f"drift {drift / t.sd:+.4f} SD, scatter {scatter / t.sd:.4f} SD"
    return Reading(value, "complete", detail)


def second_peak_change(t: Trace, o: Mapping) -> Reading:
    """Largest response during the second pulse minus that during the first."""
    if len(t.segments) != 2:
        return Reading(None, "absent", "needs two pulses")
    y = t.event - t.before
    first, second = (float(y[a : b + 1].max()) for a, b in t.segments)
    return Reading(second - first)


def returned_fraction(t: Trace, o: Mapping) -> Reading:
    """Share of the initial drop that is undone by the end of a held input."""
    drop = initial_drop(t, o)
    if drop.value is None or drop.value >= -NEGLIGIBLE_SD * t.sd:
        return Reading(None, "absent", "no initial response to return from")
    late = float((t.event - t.before)[-o["tail_knots"] :].mean())
    return Reading(1.0 - late / drop.value)


def decline_under_hold(t: Trace, o: Mapping) -> Reading:
    """Fall from the early maximum to the late mean while the input is held."""
    y = t.event - t.before
    late = float(y[-o["tail_knots"] :].mean())
    return Reading(float(y[t.onset : t.onset + o["knots"]].max()) - late)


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


# ----------------------------------------------------------- reference and forecast
def reference_trace(
    system: System, claim: Claim, rows: list[Event], values: Mapping, time, sd: float
) -> Trace:
    """Trace from clean simulated arrays; ``values`` maps event ids to the output."""
    lookup = {e.event_id: e for e in rows}
    return Trace(
        np.asarray(time, float),
        np.asarray(values[claim.event], float),
        np.asarray(values[claim.control], float),
        tuple(segments(system, lookup[claim.event], lookup[claim.control])),
        sd,
    )


def _submitted(record, output: str, clock: np.ndarray) -> tuple[np.ndarray | None, str]:
    """A finite array on the exact clock, or the reason why there is none."""
    if record is None:
        return None, "missing"
    if not isinstance(record, Mapping):
        return None, "malformed"
    if "failed" in record:
        return None, "reported failure"
    if not {"time", "targets"} <= record.keys():
        return None, "malformed"
    if not isinstance(record["targets"], Mapping) or output not in record["targets"]:
        return None, "missing output"
    try:
        raw = [np.asarray(v) for v in (record["time"], record["targets"][output])]
    except (TypeError, ValueError):
        return None, "not numeric"
    if any(v.dtype.kind not in "iuf" for v in raw):  # no strings, nulls or booleans
        return None, "not numeric"
    time, values = (v.astype(float) for v in raw)
    if time.shape != clock.shape or not np.array_equal(time, clock):
        return None, "wrong clock"
    if values.shape != clock.shape:
        return None, "wrong length"
    if not np.all(np.isfinite(values)):
        return None, "not finite"
    return values, ""


def forecast_trace(
    claim: Claim, reference: Trace, forecast: Mapping | None
) -> tuple[Trace | None, str]:
    """Check a submitted forecast. No reference output is ever copied into it."""
    if not isinstance(forecast, Mapping):
        return None, "event missing; control missing"
    arrays, problems = [], []
    for name, event_id in (("event", claim.event), ("control", claim.control)):
        values, problem = _submitted(
            forecast.get(event_id), claim.output, reference.time
        )
        arrays.append(values)
        if problem:
            problems.append(f"{name} {problem}")
    if problems:
        return None, "; ".join(problems)
    return Trace(reference.time, *arrays, reference.segments, reference.sd), ""


# ------------------------------------------------------------------------ scoring
def threshold(component: Component, trace: Trace, scale: float) -> float:
    """Negligible size of a component in its own physical unit."""
    if component.unit == "output":
        return component.negligible * trace.sd
    if component.unit == "time":
        return component.negligible * scale
    return component.negligible


def reference_status(component: Component, reading: Reading, limit: float) -> str:
    """Can the reference support this question at all?"""
    if component.rule == "holds":
        held = reading.value is not None and reading.value <= 1.0
        return "informative" if held else "absent"
    if reading.status == "absent" or reading.value is None:
        return "absent"
    if abs(reading.value) < limit:
        return "weak"
    if reading.status == "censored" and component.rule != "sign":
        return "censored"
    return "informative"


def outcome(
    component: Component, reference: Reading, forecast: Reading, limit: float
) -> str:
    """Compare two readings for an informative reference. The order of tests matters."""
    p = forecast.value
    if p is None or not np.isfinite(p) or forecast.status == "absent":
        return "miss"
    if component.rule == "holds":
        return "match" if p <= 1.0 else "miss"
    if abs(p) < limit or np.sign(p) != np.sign(reference.value):
        return "miss"
    if component.rule == "sign":
        return "match"
    if forecast.status == "censored":
        return "sign_only"
    low, high = RATIO
    return "match" if low <= p / reference.value <= high else "sign_only"


def response_outcome(error: float, control: float) -> str:
    """A clear, a partial or no improvement over the simple control's error."""
    if error >= control:
        return "miss"
    return "match" if error <= RATIO[0] * control else "sign_only"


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

    ``simple`` is the simple control's output for the claim's event.
    """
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
    error, limit = response_error(reference, simple), NEGLIGIBLE_SD * reference.sd
    rows[RESPONSE] = common | {
        "component": RESPONSE,
        "rule": "smaller_error",
        "unit": "output",
        "negligible": limit,
        "reference": error,
        "reference_detail": "RMS error of the simple control",
        "reference_status": "informative" if error >= limit else "weak",
    }
    return list(rows.values())


def score(
    claim: Claim,
    reference: Trace,
    forecast: Mapping | None,
    simple: np.ndarray,
    scale: float,
) -> list[dict]:
    """Add the forecast's reading and outcome to every reference record.

    A missing forecast, including ``None`` from a method that crashed, is invalid.
    """
    trace, problem = forecast_trace(claim, reference, forecast)
    lookup = {c.key: c for c in claim.components}
    rows: dict[str, dict] = {}
    for row in describe(claim, reference, simple, scale):
        c = lookup.get(row["component"])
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
    if (
        sum(counts[k] for k in SCORED) != counts["informative"]
        or sum(counts[k] for k in REFERENCE_STATUS) != counts["planned"]
    ):
        raise ValueError("scored components do not add up to the design")
    return counts
