"""Event manifests and exact input knots.

Every external input is the continuous piecewise-linear interpolant through the
published knots, and the reference integrator restarts at every knot. A command
written as a rectangle is defined by its sampled values: a pulse on [a, b) ramps
over the knot interval before each corner, which keeps its area. Generators,
readers and scorers therefore integrate the same signal.

Each event names a matched control with the same starts and preparation, and
the type of contrast it supports. Controls that are not themselves scheduled
events are private and never released.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autoformalism.benchmarks.expansion.systems import System

KNOTS = 601  # template: 0..60 in steps of 0.1; chemotaxis: 0..600 s in steps of 1 s
SPLITS = ("train", "validation", "test", "control")


@dataclass(frozen=True)
class Event:
    """One run: a shape per input, observed-start shifts and its matched control."""

    event_id: str
    split: str
    shapes: tuple[dict, ...]
    shift: tuple[tuple[str, float], ...] = ()
    control: str = ""
    contrast: str = "none"  # input | start | none

    def as_json(self) -> dict:
        return {
            "event_id": self.event_id,
            "split": self.split,
            "shapes": list(self.shapes),
            "start_shift_units": dict(self.shift),
            "matched_control": self.control,
            "contrast": self.contrast,
        }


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


def input_knots(system: System, events: list[Event]) -> np.ndarray:
    """Array (n_inputs, n_events, n_knots) of commanded input values."""
    out = np.empty((len(system.inputs), len(events), KNOTS))
    for j, event in enumerate(events):
        if len(event.shapes) != len(system.inputs):
            raise ValueError(f"{event.event_id}: one shape per input is required")
        for i, spec in enumerate(event.shapes):
            if system.key == "chemotaxis":
                out[i, j] = seconds_shape(spec)
            else:
                out[i, j] = system.nominal[i] + system.delta[i] * template_shape(spec)
    return out


# ------------------------------------------------------------------- schedules
C = {"kind": "constant"}


def _pulse(a, b, amp):
    return {"kind": "pulse", "start": a, "end": b, "amplitude": amp}


def _step(a, amp):
    return {"kind": "step", "start": a, "amplitude": amp}


def _sine(p, amp):
    return {"kind": "sine", "period": p, "amplitude": amp}


def _template(system: System) -> list[Event]:
    """The 16/4/6 alien-device template plus the private shifted control."""
    key = system.shift_keys[0] if system.shift_keys else None

    def ev(name, split, shape, shift=None, control="train_zero", contrast="input"):
        s = ((key, shift),) if shift is not None else ()
        return Event(f"{split}_{name}", split, (shape,), s, control, contrast)

    rows = [Event("train_zero", "train", (C,), (), "", "none")]
    rows += [
        ev(f"pulse_{n}", "train", _pulse(8, 12, a))
        for n, a in (("m1", -1), ("m0p5", -0.5), ("p0p5", 0.5), ("p1", 1))
    ]
    rows += [
        ev(f"step_{n}", "train", _step(8, a))
        for n, a in (("m0p75", -0.75), ("p0p5", 0.5), ("p1", 1))
    ]
    rows += [ev(f"sine_p{p}", "train", _sine(p, 0.8)) for p in (8, 16, 32)]
    rows += [
        ev(
            "chirp_32_to_8",
            "train",
            {"kind": "chirp", "period_start": 32, "period_end": 8, "amplitude": 0.8},
        ),
        ev(
            "multi_pulse_a",
            "train",
            {"kind": "pulses", "pulses": [[8, 12, 1], [32, 36, -0.7]]},
        ),
        ev(
            "multi_pulse_b",
            "train",
            {"kind": "pulses", "pulses": [[15, 20, -1], [42, 48, 0.8]]},
        ),
    ]
    if key is not None:
        rows += [
            ev("initial_output_a", "train", C, 0.5, contrast="start"),
            ev("initial_output_b", "train", C, -0.5, contrast="start"),
        ]
    else:  # no admissible start shift: replace with command changes
        rows += [
            ev("early_reduction", "train", _pulse(4, 16, -0.8)),
            ev("late_increase", "train", _step(24, 0.8)),
        ]
    rows += [
        ev("pulse_mid", "validation", _pulse(10, 15, 0.75)),
        ev("pulse_negative_mid", "validation", _pulse(20, 26, -0.65)),
        ev("sine_p12", "validation", _sine(12, 0.7)),
        ev("sine_p24", "validation", _sine(24, -0.7)),
        ev("amplitude_extrapolation", "test", _pulse(8, 12, 1.2)),
        ev("fast_frequency", "test", _sine(5, 0.8)),
        ev(
            "unseen_chirp",
            "test",
            {"kind": "chirp", "period_start": 20, "period_end": 5, "amplitude": 0.9},
        ),
        ev(
            "delayed_multi_pulse",
            "test",
            {"kind": "pulses", "pulses": [[35, 39, 1], [50, 55, -1]]},
        ),
    ]
    if key is not None:
        rows += [
            ev("initial_output_extrapolation", "test", C, 0.8, contrast="start"),
            ev(
                "combined_shift",
                "test",
                _pulse(20, 28, -1.1),
                -0.8,
                control="control_shift_m0p8",
            ),
            ev("shift_m0p8", "control", C, -0.8, contrast="start"),
        ]
    else:
        rows += [
            ev("extended_reduction", "test", _pulse(4, 28, -0.8)),
            ev("strong_reduction", "test", _pulse(20, 28, -1.1)),
        ]
    return rows


def _rivalry() -> list[Event]:
    """Two-input schedule: each eye alone, both, neither, opposed, on backgrounds."""

    def ev(name, split, left, right, shift=(), control="train_zero", contrast="input"):
        return Event(f"{split}_{name}", split, (left, right), shift, control, contrast)

    lp, rp = "left_percept", "right_percept"
    rows = [Event("train_zero", "train", (C, C), (), "", "none")]
    rows += [
        ev("left_step_p1", "train", _step(8, 1), C),
        ev("left_step_m0p75", "train", _step(8, -0.75), C),
        ev("right_step_p1", "train", C, _step(8, 1)),
        ev("right_step_m0p75", "train", C, _step(8, -0.75)),
        ev("both_step_p0p5", "train", _step(8, 0.5), _step(8, 0.5)),
        ev("opposed_step", "train", _step(8, 0.75), _step(8, -0.75)),
        ev("left_pulse_p1", "train", _pulse(8, 20, 1), C),
        ev("right_pulse_m1", "train", C, _pulse(8, 20, -1)),
        ev(
            "left_pulse_on_right_background",
            "train",
            _pulse(8, 20, 1),
            {"kind": "constant", "value": 0.5},
        ),
        ev(
            "right_pulse_on_left_background",
            "train",
            {"kind": "constant", "value": -0.5},
            _pulse(8, 20, 1),
        ),
        ev("left_sine_p16", "train", _sine(16, 0.8), C),
        ev("right_sine_p32", "train", C, _sine(32, 0.8)),
        ev("alternating_pulses", "train", _pulse(8, 20, 1), _pulse(32, 44, 1)),
        ev("initial_output_a", "train", C, C, ((lp, 0.5),), contrast="start"),
        ev("initial_output_b", "train", C, C, ((rp, -0.5),), contrast="start"),
        ev("left_pulse_mid", "validation", _pulse(10, 25, 0.75), C),
        ev("right_pulse_negative", "validation", C, _pulse(20, 32, -0.65)),
        ev("both_sine_p12", "validation", _sine(12, 0.7), _sine(12, 0.7)),
        ev("left_sine_p24", "validation", _sine(24, -0.7), C),
        ev("amplitude_extrapolation", "test", _step(8, 1.2), C),
        ev("fast_frequency", "test", _sine(5, 0.8), C),
        ev("antiphase_sine", "test", _sine(16, 0.8), _sine(16, -0.8)),
        ev("delayed_multi_pulse", "test", _pulse(35, 45, 1), _pulse(48, 58, -1)),
        ev(
            "initial_output_extrapolation", "test", C, C, ((lp, 0.8),), contrast="start"
        ),
        ev(
            "combined_shift",
            "test",
            _pulse(20, 32, -1.1),
            C,
            ((rp, -0.8),),
            control="control_shift_right_m0p8",
        ),
        ev("shift_right_m0p8", "control", C, C, ((rp, -0.8),), contrast="start"),
    ]
    return rows


def _levels(*pairs):
    return {"kind": "levels", "levels": [[0, 0.0], *[[t, float(v)] for t, v in pairs]]}


def _ramp(base, rate, start=20, ramp_start=150, ramp_end=450):
    return {
        "kind": "exp_ramp",
        "base": base,
        "start": start,
        "ramp_start": ramp_start,
        "ramp_end": ramp_end,
        "rate": rate,
    }


def _esine(frequency, amplitude=0.3, base=50.0):
    return {
        "kind": "exp_sine",
        "base": base,
        "start": 20,
        "sine_start": 150,
        "amplitude": amplitude,
        "frequency": frequency,
    }


def _chemotaxis() -> list[Event]:
    """Every event starts adapted to zero attractant; changes happen inside the run."""

    def ev(name, split, shape):
        return Event(f"{split}_{name}", split, (shape,), (), "train_zero", "input")

    rows = [Event("train_zero", "train", (_levels(),), (), "", "none")]
    rows += [ev(f"step_{v}", "train", _levels((60, v))) for v in (1, 2, 5, 20, 100)]
    rows += [
        ev("pulse_50_for_60s", "train", _levels((60, 50), (120, 0))),
        ev("pulse_5_for_30s", "train", _levels((60, 5), (90, 0))),
        ev("staircase_10_50", "train", _levels((60, 10), (240, 50))),
        ev("adapt_then_remove_100", "train", _levels((60, 100), (360, 0))),
        ev("ramp_up_r0p004", "train", _ramp(10.0, 0.004)),
        ev("ramp_up_r0p008", "train", _ramp(10.0, 0.008)),
        ev(
            "ramp_down_r0p006",
            "train",
            _ramp(200.0, -0.006, ramp_start=250, ramp_end=550),
        ),
        ev("sine_nu0p005", "train", _esine(0.005)),
        ev("sine_nu0p01", "train", _esine(0.01)),
        ev("two_pulses_20", "train", _levels((60, 20), (120, 0), (300, 20), (360, 0))),
        ev("step_50", "validation", _levels((60, 50))),
        ev("ramp_up_r0p006", "validation", _ramp(10.0, 0.006)),
        ev("sine_nu0p0075", "validation", _esine(0.0075)),
        ev("pulse_10_for_45s", "validation", _levels((60, 10), (105, 0))),
        ev("step_1000", "test", _levels((60, 1000))),
        ev("ramp_up_r0p012", "test", _ramp(10.0, 0.012)),
        ev("removal_after_500", "test", _levels((20, 500), (400, 0))),
        ev("fast_sine_nu0p04", "test", _esine(0.04)),
        ev("large_sine_a0p6", "test", _esine(0.01, amplitude=0.6)),
        ev("step_during_adaptation", "test", _levels((60, 20), (120, 200))),
    ]
    return rows


def events(system: System) -> list[Event]:
    """Frozen development manifest for one system (all splits and private controls)."""
    if system.key == "chemotaxis":
        rows = _chemotaxis()
    elif len(system.inputs) == 2:
        rows = _rivalry()
    else:
        rows = _template(system)
    ids = [e.event_id for e in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event identifier")
    counts = {s: sum(e.split == s for e in rows) for s in SPLITS}
    if (counts["train"], counts["validation"], counts["test"]) != (16, 4, 6):
        raise ValueError(f"{system.key}: expected 16/4/6 events, got {counts}")
    known = set(ids)
    if any(e.control and e.control not in known for e in rows):
        raise ValueError("matched control missing from manifest")
    return rows
