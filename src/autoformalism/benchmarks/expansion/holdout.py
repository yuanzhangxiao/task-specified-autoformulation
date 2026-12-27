"""Held-out schedules: development defaults or a privately drawn, locked version.

The development schedule is public, so it can qualify the design but cannot
support a prospective comparison. ``draw`` produces fresh schedules of the same
types from a private key: onsets, widths, amplitudes, rates and start shifts are
drawn on the knot grid from the ranges written below. Both versions use the same
code, counts, controls and checks. ``lock`` binds a private schedule to a public
digest that reveals nothing about its content.

Splits: 4 validation events, 6 test events, the challenge events that the withheld
consequences need, and the matched controls. Every matched control is itself part
of the held-out request, so a forecast file is complete on its own.
"""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.expansion.events import (
    C,
    Event,
    exp_sine,
    levels,
    pulse,
    ramp,
    sine,
    step,
    training,
    validate,
)
from autoformalism.benchmarks.expansion.systems import System
from autoformalism.fitting.public_fitting import content_sha256

PROTOCOL = "expansion-holdout-1"
COUNTS = {"validation": 4, "test": 6}
SPLITS = ("validation", "test", "challenge", "control")
REST = "control_rest"
FUTURE = {"validation": ("validation",), "test": ("test", "challenge", "control")}
ROLES = {  # what a held-out event is for: its split decides it
    "validation": "forecast",
    "test": "forecast",
    "challenge": "challenge",
    "control": "control",
}
MINIMUM_KEY_LENGTH = 32


class Pick:
    """Return the development default, or draw on the grid from a private stream."""

    def __init__(self, stream: np.random.Generator | None = None):
        self.stream = stream

    def __call__(self, default: float, low: float, high: float, grid: float) -> float:
        size = round((high - low) / grid)
        place = (default - low) / grid
        if not 0 <= place <= size or abs(place - round(place)) > 1e-9:
            raise ValueError(f"default {default} is not in the declared range")
        if self.stream is None:
            return default
        return round(low + grid * int(self.stream.integers(0, size + 1)), 6)


def _held_out(name, split, shapes, shift=(), control=REST, contrast="single_input"):
    return Event(f"{split}_{name}", split, tuple(shapes), shift, control, contrast)


def _pair(onset: float, gap: float, width: float = 4) -> dict:
    second = round(onset + width + gap, 6)
    return {
        "kind": "pulses",
        "pulses": [[onset, onset + width, 1], [second, round(second + width, 6), 1]],
    }


def _template(system: System, pick: Pick) -> list[Event]:
    """One-input template systems, including the SEIR design without start shifts."""
    key = system.shift_keys[0] if system.shift_keys else None
    ev = _held_out
    a, w = pick(10, 8, 14, 0.5), pick(5, 3, 6, 0.5)
    b, v = pick(20, 16, 24, 0.5), pick(6, 4, 8, 0.5)
    rows = [
        ev("pulse_mid", "validation", [pulse(a, a + w, pick(0.75, 0.6, 0.9, 0.05))]),
        ev(
            "pulse_negative_mid",
            "validation",
            [pulse(b, b + v, -pick(0.65, 0.5, 0.8, 0.05))],
        ),
        ev(
            "sine_p12",
            "validation",
            [sine(pick(12, 10, 14, 0.5), pick(0.7, 0.6, 0.8, 0.05))],
        ),
        ev(
            "sine_p24",
            "validation",
            [sine(pick(24, 20, 28, 1), -pick(0.7, 0.6, 0.8, 0.05))],
        ),
    ]
    a = pick(8, 6, 12, 0.5)
    c, d = pick(35, 32, 36, 0.5), pick(50, 46, 52, 0.5)
    rows += [
        ev(
            "amplitude_extrapolation",
            "test",
            [pulse(a, a + 4, pick(1.2, 1.1, 1.3, 0.05))],
        ),
        ev(
            "fast_frequency",
            "test",
            [sine(pick(5, 4, 6, 0.5), pick(0.8, 0.7, 0.9, 0.05))],
        ),
        ev(
            "unseen_chirp",
            "test",
            [
                {
                    "kind": "chirp",
                    "period_start": pick(20, 18, 24, 1),
                    "period_end": pick(5, 4, 6, 0.5),
                    "amplitude": pick(0.9, 0.8, 1.0, 0.05),
                }
            ],
        ),
        ev(
            "delayed_multi_pulse",
            "test",
            [{"kind": "pulses", "pulses": [[c, c + 4, 1], [d, d + 5, -1]]}],
        ),
    ]
    controls = [Event(REST, "control", (C,))]
    if key is None:
        e, f = pick(28, 22, 28, 0.5), pick(20, 16, 22, 0.5)
        rows += [
            ev("extended_reduction", "test", [pulse(4, e, -0.8)]),
            ev(
                "strong_reduction",
                "test",
                [pulse(f, f + 8, -pick(1.1, 1.0, 1.2, 0.05))],
            ),
            # Released early enough for the delayed peak to fall inside the horizon.
            ev(
                "moved_release",
                "challenge",
                [pulse(4, pick(20, 18, 22, 0.5), -0.8)],
            ),
        ]
        return rows + controls
    up, down = pick(0.8, 0.7, 0.9, 0.05), pick(0.8, 0.7, 0.9, 0.05)
    a, w = pick(20, 16, 22, 0.5), pick(8, 6, 9, 0.5)
    rows += [
        ev(
            "initial_output_extrapolation",
            "test",
            [C],
            ((key, up),),
            contrast="start",
        ),
        ev(
            "combined_shift",
            "test",
            [pulse(a, a + w, -pick(1.1, 1.0, 1.2, 0.05))],
            ((key, -down),),
            control="control_shifted_start",
        ),
    ]
    a, w = pick(6, 4, 6, 0.5), pick(10, 8, 10, 0.5)
    b, v = pick(6, 4, 6, 0.5), pick(10, 8, 10, 0.5)
    rows += [
        ev("long_pulse", "challenge", [pulse(a, a + w, pick(1.0, 0.9, 1.1, 0.05))]),
        ev(
            "long_reduction",
            "challenge",
            [pulse(b, b + v, -pick(1.0, 0.9, 1.1, 0.05))],
        ),
        ev(
            "pair_near",
            "challenge",
            [_pair(pick(6, 4, 8, 0.5), pick(3, 2, 4, 0.5))],
        ),
        ev(
            "pair_far",
            "challenge",
            [_pair(pick(6, 4, 8, 0.5), pick(10, 8, 12, 0.5))],
        ),
    ]
    controls.append(
        Event("control_shifted_start", "control", (C,), ((key, -down),), REST, "start")
    )
    return rows + controls


def _rivalry(pick: Pick) -> list[Event]:
    """Two-input held-out events; joint interventions are labelled as such."""
    ev = _held_out
    lp, rp = "left_percept", "right_percept"
    a, w = pick(10, 8, 14, 0.5), pick(15, 10, 16, 0.5)
    b, v = pick(20, 16, 24, 0.5), pick(12, 10, 14, 0.5)
    p, q = pick(12, 10, 14, 0.5), pick(0.7, 0.6, 0.8, 0.05)
    rows = [
        ev("left_pulse_mid", "validation", [pulse(a, a + w, 0.75), C]),
        ev("right_pulse_negative", "validation", [C, pulse(b, b + v, -0.65)]),
        ev(
            "both_sine_p12",
            "validation",
            [sine(p, q), sine(p, q)],
            contrast="joint_inputs",
        ),
        ev("left_sine_p24", "validation", [sine(pick(24, 20, 28, 1), -0.7), C]),
    ]
    p, q = pick(16, 13, 19, 1), pick(0.8, 0.7, 0.9, 0.05)
    c, d = pick(35, 32, 36, 0.5), pick(48, 47, 50, 0.5)
    up, down = pick(0.8, 0.7, 0.9, 0.05), pick(0.8, 0.7, 0.9, 0.05)
    e, x = pick(20, 16, 22, 0.5), pick(12, 10, 14, 0.5)
    rows += [
        ev(
            "amplitude_extrapolation",
            "test",
            [step(pick(8, 6, 12, 0.5), pick(1.2, 1.1, 1.3, 0.05)), C],
        ),
        ev("fast_frequency", "test", [sine(pick(5, 4, 6, 0.5), 0.8), C]),
        ev(
            "antiphase_sine",
            "test",
            [sine(p, q), sine(p, -q)],
            contrast="joint_inputs",
        ),
        ev(
            "delayed_multi_pulse",
            "test",
            [pulse(c, c + 10, 1), pulse(d, d + 10, -1)],
            contrast="joint_inputs",
        ),
        ev(
            "initial_output_extrapolation",
            "test",
            [C, C],
            ((lp, up),),
            contrast="start",
        ),
        ev(
            "combined_shift",
            "test",
            [pulse(e, e + x, -pick(1.1, 1.0, 1.2, 0.05)), C],
            ((rp, -down),),
            control="control_shifted_start",
        ),
    ]
    a, w = pick(8, 6, 10, 0.5), pick(16, 14, 18, 0.5)
    b, v = pick(8, 6, 10, 0.5), pick(5, 4, 7, 0.5)
    rows += [  # one eye alone, then nominal input to the end of the run
        ev(
            "left_long_pulse",
            "challenge",
            [pulse(a, a + w, pick(0.9, 0.8, 1.1, 0.05)), C],
        ),
        ev("left_brief_pulse", "challenge", [pulse(b, b + v, 1), C]),
        Event(REST, "control", (C, C)),
        Event(
            "control_shifted_start", "control", (C, C), ((rp, -down),), REST, "start"
        ),
    ]
    return rows


def _chemotaxis(pick: Pick) -> list[Event]:
    ev = _held_out
    hold = pick(45, 40, 50, 1)
    first = pick(20, 15, 25, 1)
    return [
        ev("step_50", "validation", [levels((60, pick(50, 30, 70, 5)))]),
        ev(
            "ramp_up_r0p006",
            "validation",
            [ramp(10.0, pick(0.006, 0.005, 0.007, 0.0005))],
        ),
        ev("sine_nu0p0075", "validation", [exp_sine(pick(0.0075, 0.006, 0.009, 5e-4))]),
        ev("pulse_10_for_45s", "validation", [levels((60, 10), (60 + hold, 0))]),
        ev("step_1000", "test", [levels((60, pick(1000, 600, 1200, 50)))]),
        ev("ramp_up_r0p012", "test", [ramp(10.0, pick(0.012, 0.011, 0.014, 0.0005))]),
        ev(
            "removal_after_500",
            "test",
            [levels((20, pick(500, 300, 700, 50)), (400, 0))],
        ),
        ev("fast_sine_nu0p04", "test", [exp_sine(pick(0.04, 0.03, 0.05, 0.0025))]),
        ev(
            "large_sine_a0p6",
            "test",
            [exp_sine(0.01, amplitude=pick(0.6, 0.5, 0.7, 0.05))],
        ),
        ev(
            "step_during_adaptation",
            "test",
            [levels((60, first), (pick(120, 100, 140, 5), 10 * first))],
        ),
        Event(REST, "control", (levels(),)),
    ]


def _build(system: System, pick: Pick) -> list[Event]:
    if system.key == "chemotaxis":
        rows = _chemotaxis(pick)
    elif len(system.inputs) == 2:
        rows = _rivalry(pick)
    else:
        rows = _template(system, pick)
    return check(system, rows)


def check(system: System, rows: list[Event]) -> list[Event]:
    """Fixed counts, known splits, truthful comparisons and no reuse of training."""
    if any(e.split not in SPLITS for e in rows):
        raise ValueError("held-out events need a held-out split")
    for split, count in COUNTS.items():
        if sum(e.split == split for e in rows) != count:
            raise ValueError(f"{system.key}: expected {count} {split} events")
    validate(system, rows)
    seen = {json.dumps([e.shapes, e.shift]) for e in training(system)}
    for e in rows:
        if e.split != "control" and json.dumps([e.shapes, e.shift]) in seen:
            raise ValueError(f"{e.event_id} repeats a training event")
    return rows


def roles(rows: list[Event], phase: str) -> dict[str, str]:
    """Role of every private event that a phase requests, for the design file."""
    return {e.event_id: ROLES[e.split] for e in rows if e.split in FUTURE[phase]}


def development(system: System) -> list[Event]:
    """The public development schedule. Design checks only."""
    return _build(system, Pick())


def draw(system: System, key: str) -> list[Event]:
    """A fresh schedule from a private key, independent across systems."""
    if not isinstance(key, str) or len(key) < MINIMUM_KEY_LENGTH:
        raise ValueError("use a private key of at least 32 characters")
    seed = sha256(f"{PROTOCOL}|{system.key}|{key}".encode()).hexdigest()
    return _build(system, Pick(np.random.Generator(np.random.PCG64(int(seed, 16)))))


def record(system: System, rows: list[Event], nonce: str) -> dict:
    """Private file content. The nonce keeps its digest from being guessed."""
    if len(nonce) < MINIMUM_KEY_LENGTH:
        raise ValueError("use a nonce of at least 32 characters")
    return {
        "protocol": PROTOCOL,
        "system": system.key,
        "nonce": nonce,
        "events": [e.as_json() for e in rows],
    }


def load(system: System, path: Path, expected: str) -> list[Event]:
    """Read a locked schedule only if it matches the digest published earlier."""
    data = json.loads(path.read_text())
    if content_sha256(data) != expected:
        raise ValueError("schedule differs from its published commitment")
    if data["protocol"] != PROTOCOL or data["system"] != system.key:
        raise ValueError("schedule belongs to another protocol or system")
    return check(system, [Event.from_json(e) for e in data["events"]])
