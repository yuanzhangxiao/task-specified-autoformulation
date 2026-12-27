"""Input shapes, exact knots, matched comparisons and the training schedules.

Every external input is the continuous piecewise-linear interpolant through the
published knots, and the reference integrator restarts at every knot. A command
written as a rectangle is defined by its sampled values: a pulse on [a, b) ramps
over the knot interval before each corner, which keeps its area. Generators,
readers and scorers therefore integrate the same signal.

Only the 16 training events of each system live here, so training data can be
rebuilt without any future schedule. Held-out schedules are in :mod:`holdout`.

Each event names a control and the kind of comparison it supports. The kind is
checked against the knots and starts, never taken on trust: a claim about one
input needs equal starts and equal histories of every other input.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autoformalism.benchmarks.expansion.systems import System

KNOTS = 601  # template: 0..60 in steps of 0.1; chemotaxis: 0..600 s in steps of 1 s
CONTRASTS = ("none", "start", "single_input", "joint_inputs")
TRAINING_EVENTS = 16


@dataclass(frozen=True)
class Event:
    """One run: a shape per input, observed-start shifts and its matched control."""

    event_id: str
    split: str
    shapes: tuple[dict, ...]
    shift: tuple[tuple[str, float], ...] = ()
    control: str = ""
    contrast: str = "none"

    def as_json(self) -> dict:
        return {
            "event_id": self.event_id,
            "split": self.split,
            "shapes": list(self.shapes),
            "start_shift_units": dict(self.shift),
            "matched_control": self.control,
            "contrast": self.contrast,
        }

    @classmethod
    def from_json(cls, record: dict) -> Event:
        return cls(
            record["event_id"],
            record["split"],
            tuple(record["shapes"]),
            tuple(record["start_shift_units"].items()),
            record["matched_control"],
            record["contrast"],
        )


# ----------------------------------------------------------------- input shapes
def _knot(value: float, per_unit: int) -> int:
    k = round(value * per_unit)
    if abs(k - value * per_unit) > 1e-9:
        raise ValueError(f"corner {value} is not on the knot grid")
    return k


def template_shape(spec: dict) -> np.ndarray:
    """Shape in amplitude units on the 601 template knots (0.1 template units)."""
    index = np.arange(KNOTS)
    tau = index / 10.0
    kind = spec["kind"]

    def window(a, b):
        return ((index >= _knot(a, 10)) & (index < _knot(b, 10))).astype(float)

    if kind == "constant":
        return np.full(KNOTS, float(spec.get("value", 0.0)))
    if kind == "pulse":
        return spec["amplitude"] * window(spec["start"], spec["end"])
    if kind == "step":
        return spec["amplitude"] * (index >= _knot(spec["start"], 10)).astype(float)
    if kind == "sine":
        return spec["amplitude"] * np.sin(2 * np.pi * tau / spec["period"])
    if kind == "chirp":
        f0, f1 = 1 / spec["period_start"], 1 / spec["period_end"]
        return spec["amplitude"] * np.sin(
            2 * np.pi * (f0 * tau + 0.5 * (f1 - f0) * tau**2 / 60)
        )
    if kind == "pulses":
        return sum(a * window(s, e) for s, e, a in spec["pulses"])
    raise ValueError(f"unknown template shape {kind}")


def seconds_shape(spec: dict) -> np.ndarray:
    """Attractant schedule in uM on 601 knots one second apart."""
    t = np.arange(KNOTS, dtype=float)
    kind = spec["kind"]
    if kind == "levels":
        out = np.zeros(KNOTS)
        for start, level in spec["levels"]:
            out[np.arange(KNOTS) >= _knot(start, 1)] = level
        return out
    if kind == "exp_ramp":
        out = np.where(t >= spec["start"], spec["base"], 0.0)
        ramp = t >= spec["ramp_start"]
        span = np.minimum(t, spec["ramp_end"]) - spec["ramp_start"]
        out[ramp] = spec["base"] * np.exp(spec["rate"] * span[ramp])
        return out
    if kind == "exp_sine":
        out = np.where(t >= spec["start"], spec["base"], 0.0)
        wave = t >= spec["sine_start"]
        phase = 2 * np.pi * spec["frequency"] * (t - spec["sine_start"])
        out[wave] = spec["base"] * np.exp(spec["amplitude"] * np.sin(phase[wave]))
        return out
    raise ValueError(f"unknown attractant shape {kind}")


def clock(system: System) -> np.ndarray:
    """Physical knot times; the observation clock equals the forcing clock."""
    if system.key == "chemotaxis":
        return np.arange(KNOTS, dtype=float)
    return system.scale * np.arange(KNOTS) / 10.0


def event_knots(system: System, event: Event) -> np.ndarray:
    """Array (n_inputs, n_knots) of the commanded input values of one event."""
    if len(event.shapes) != len(system.inputs):
        raise ValueError(f"{event.event_id}: one shape per input is required")
    if system.key == "chemotaxis":
        return np.array([seconds_shape(spec) for spec in event.shapes])
    return np.array(
        [
            system.nominal[i] + system.delta[i] * template_shape(spec)
            for i, spec in enumerate(event.shapes)
        ]
    )


def input_knots(system: System, events: list[Event]) -> np.ndarray:
    """Array (n_inputs, n_events, n_knots) of commanded input values."""
    return np.stack([event_knots(system, e) for e in events], axis=1)


# ----------------------------------------------------------- matched comparison
def differing(inputs: np.ndarray, others: np.ndarray) -> list[tuple[int, int]]:
    """Half-open knot ranges on which any input, one per row, differs."""
    differs = np.any(inputs != others, axis=0)
    edges = np.flatnonzero(np.diff(np.r_[False, differs, False].astype(int)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def segments(system: System, event: Event, control: Event) -> list[tuple[int, int]]:
    """Half-open knot ranges on which any input value differs from the control."""
    return differing(event_knots(system, event), event_knots(system, control))


def comparison(system: System, event: Event, control: Event) -> dict:
    """What varies between an event and its control, read from knots and starts.

    Linear interpolation makes two signals agree only up to the knot before the
    first differing value, so ``single_input_until_knot`` is the last knot at which
    a difference can still be attributed to the first input alone.
    """
    differs = event_knots(system, event) != event_knots(system, control)
    first = {
        q.key: int(np.argmax(row))
        for q, row in zip(system.inputs, differs, strict=True)
        if row.any()
    }
    same_start = dict(event.shift) == dict(control.shift)
    if first and not same_start:
        raise ValueError(f"{event.event_id}: starts and inputs both differ")
    if not first and same_start:
        raise ValueError(f"{event.event_id}: identical to its control")
    onsets = sorted(first.items(), key=lambda item: item[1])
    until = None
    if len(onsets) == 1:
        until = KNOTS - 1
    elif len(onsets) > 1 and onsets[1][1] > onsets[0][1]:
        until = onsets[1][1] - 1
    kind = (
        "start" if not first else "single_input" if len(first) == 1 else "joint_inputs"
    )
    return {
        "control": control.event_id,
        "contrast": kind,
        "changed_inputs": [k for k, _ in onsets],
        "equal_starts": same_start,
        "single_input_until_knot": until,
    }


def validate(system: System, rows: list[Event], known: list[Event] = ()) -> None:
    """Unique identities, resolvable controls and truthful comparison labels."""
    ids = [e.event_id for e in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event identifier")
    lookup = {e.event_id: e for e in (*known, *rows)}
    for e in rows:
        if e.contrast not in CONTRASTS:
            raise ValueError(f"{e.event_id}: unknown contrast {e.contrast}")
        if (e.contrast == "none") != (not e.control):
            raise ValueError(f"{e.event_id}: a contrast needs exactly one control")
        if not e.control:
            continue
        if e.control not in lookup:
            raise ValueError(f"{e.event_id}: matched control missing")
        found = comparison(system, e, lookup[e.control])["contrast"]
        if found != e.contrast:
            raise ValueError(f"{e.event_id}: declared {e.contrast}, knots say {found}")


# ------------------------------------------------------------------- schedules
C = {"kind": "constant"}


def pulse(a, b, amp):
    return {"kind": "pulse", "start": a, "end": b, "amplitude": amp}


def step(a, amp):
    return {"kind": "step", "start": a, "amplitude": amp}


def sine(p, amp):
    return {"kind": "sine", "period": p, "amplitude": amp}


def levels(*pairs):
    return {"kind": "levels", "levels": [[0, 0.0], *[[t, float(v)] for t, v in pairs]]}


def ramp(base, rate, start=20, ramp_start=150, ramp_end=450):
    return {
        "kind": "exp_ramp",
        "base": base,
        "start": start,
        "ramp_start": ramp_start,
        "ramp_end": ramp_end,
        "rate": rate,
    }


def exp_sine(frequency, amplitude=0.3, base=50.0):
    return {
        "kind": "exp_sine",
        "base": base,
        "start": 20,
        "sine_start": 150,
        "amplitude": amplitude,
        "frequency": frequency,
    }


def _template(system: System) -> list[Event]:
    """The 16 training events of the alien-device template."""
    key = system.shift_keys[0] if system.shift_keys else None

    def ev(name, shape, shift=None, contrast="single_input"):
        s = ((key, shift),) if shift is not None else ()
        return Event(f"train_{name}", "train", (shape,), s, "train_zero", contrast)

    rows = [Event("train_zero", "train", (C,))]
    rows += [
        ev(f"pulse_{n}", pulse(8, 12, a))
        for n, a in (("m1", -1), ("m0p5", -0.5), ("p0p5", 0.5), ("p1", 1))
    ]
    rows += [
        ev(f"step_{n}", step(8, a))
        for n, a in (("m0p75", -0.75), ("p0p5", 0.5), ("p1", 1))
    ]
    rows += [ev(f"sine_p{p}", sine(p, 0.8)) for p in (8, 16, 32)]
    rows += [
        ev(
            "chirp_32_to_8",
            {"kind": "chirp", "period_start": 32, "period_end": 8, "amplitude": 0.8},
        ),
        ev("multi_pulse_a", {"kind": "pulses", "pulses": [[8, 12, 1], [32, 36, -0.7]]}),
        ev(
            "multi_pulse_b",
            {"kind": "pulses", "pulses": [[15, 20, -1], [42, 48, 0.8]]},
        ),
    ]
    if key is not None:
        rows += [
            ev("initial_output_a", C, 0.5, "start"),
            ev("initial_output_b", C, -0.5, "start"),
        ]
    else:  # no admissible start shift: replace with command changes
        rows += [
            ev("early_reduction", pulse(4, 16, -0.8)),
            ev("late_increase", step(24, 0.8)),
        ]
    return rows


def _rivalry() -> list[Event]:
    """Two inputs. Each eye's pulse forms a 2 x 2 design with a step of the other eye.

    Left: {right nominal, right step +1} x {no pulse, left pulse +1}. Right: {left
    nominal, left step -0.75} x {no pulse, right pulse -1}. Every cell is a training
    event, so each background pulse has a control with the same history of the other
    eye, and the pulse has the same direction and timing on both backgrounds.
    """

    def ev(name, left, right, shift=(), control="train_zero", contrast="single_input"):
        return Event(f"train_{name}", "train", (left, right), shift, control, contrast)

    lp, rp = "left_percept", "right_percept"
    return [
        Event("train_zero", "train", (C, C)),
        ev("left_step_p1", step(8, 1), C),
        ev("left_step_m0p75", step(8, -0.75), C),
        ev("right_step_p1", C, step(8, 1)),
        ev("right_step_m0p75", C, step(8, -0.75)),
        ev("both_step_p0p5", step(8, 0.5), step(8, 0.5), contrast="joint_inputs"),
        ev("opposed_step", step(8, 0.75), step(8, -0.75), contrast="joint_inputs"),
        ev("left_pulse_p1", pulse(24, 36, 1), C),
        ev("right_pulse_m1", C, pulse(24, 36, -1)),
        ev(
            "left_pulse_on_right_step",
            pulse(24, 36, 1),
            step(8, 1),
            control="train_right_step_p1",
        ),
        ev(
            "right_pulse_on_left_step",
            step(8, -0.75),
            pulse(24, 36, -1),
            control="train_left_step_m0p75",
        ),
        ev("left_sine_p16", sine(16, 0.8), C),
        ev("right_sine_p32", C, sine(32, 0.8)),
        ev(
            "alternating_pulses",
            pulse(8, 20, 1),
            pulse(32, 44, 1),
            contrast="joint_inputs",
        ),
        ev("initial_output_a", C, C, ((lp, 0.5),), contrast="start"),
        ev("initial_output_b", C, C, ((rp, -0.5),), contrast="start"),
    ]


def _chemotaxis() -> list[Event]:
    """Every event starts adapted to zero attractant; changes happen inside the run."""

    def ev(name, shape):
        return Event(
            f"train_{name}", "train", (shape,), (), "train_zero", "single_input"
        )

    return [
        Event("train_zero", "train", (levels(),)),
        *[ev(f"step_{v}", levels((60, v))) for v in (1, 2, 5, 20, 100)],
        ev("pulse_50_for_60s", levels((60, 50), (120, 0))),
        ev("pulse_5_for_30s", levels((60, 5), (90, 0))),
        ev("staircase_10_50", levels((60, 10), (240, 50))),
        ev("adapt_then_remove_100", levels((60, 100), (360, 0))),
        ev("ramp_up_r0p004", ramp(10.0, 0.004)),
        ev("ramp_up_r0p008", ramp(10.0, 0.008)),
        ev("ramp_down_r0p006", ramp(200.0, -0.006, ramp_start=250, ramp_end=550)),
        ev("sine_nu0p005", exp_sine(0.005)),
        ev("sine_nu0p01", exp_sine(0.01)),
        ev("two_pulses_20", levels((60, 20), (120, 0), (300, 20), (360, 0))),
    ]


def training(system: System) -> list[Event]:
    """The 16 training events of one system, checked against their own knots."""
    if system.key == "chemotaxis":
        rows = _chemotaxis()
    elif len(system.inputs) == 2:
        rows = _rivalry()
    else:
        rows = _template(system)
    if len(rows) != TRAINING_EVENTS or any(e.split != "train" for e in rows):
        raise ValueError(f"{system.key}: expected {TRAINING_EVENTS} training events")
    validate(system, rows)
    return rows
