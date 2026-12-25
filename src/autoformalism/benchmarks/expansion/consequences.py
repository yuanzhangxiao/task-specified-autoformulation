"""Withheld consequences: one predictable behaviour per design that no prompt states.

Each consequence is scored on a held-out event against its matched control with
the same starts and preparation. Definitions, true values and rules live on the
scoring side only. ``evaluate`` computes the clean reference value; ``score``
applies the predeclared rule to a submitted forecast of the same two events.
"""

from __future__ import annotations

import numpy as np

from autoformalism.benchmarks.expansion.events import Event
from autoformalism.benchmarks.expansion.simulate import Run
from autoformalism.benchmarks.expansion.systems import System

NEGLIGIBLE_SD = 0.05  # one measurement SD at the 5% noise level
RATIO = (0.5, 2.0)

TEMPLATE_SENTENCE = {
    "A1": (
        "After a pulse of F6P supply returns to its nominal level, ADP falls below its "
        "pre-pulse level before recovering."
    ),
    "A2": (
        "After a pulse of feed returns to its nominal level, iodide falls below its "
        "pre-pulse "
        "level before recovering."
    ),
    "A3": (
        "After a pulse of bias current returns to its nominal level, the voltage "
        "swings "
        "below zero before settling."
    ),
    "A4": (
        "After a pulse of nutrient supply returns to its nominal level, the nutrient "
        "concentration "
        "falls below its pre-pulse level before recovering."
    ),
    "A5": (
        "After a pulse of Y supply returns to its nominal level, X falls below its "
        "pre-pulse "
        "level before recovering."
    ),
    "A6": (
        "After a pulse of pumping returns to its nominal level, the photon number "
        "falls "
        "below its pre-pulse level before recovering."
    ),
}
DEFINITIONS = {
    **{
        key: {
            "sentence": sentence,
            "event": "test_amplitude_extrapolation",
            "control": "train_zero",
            "window_template_units": [12.0, 60.0],
            "statistic": (
                "most negative contrast (event minus control) after the commanded "
                "pulse "
                "has returned"
            ),
        }
        for key, sentence in TEMPLATE_SENTENCE.items()
    },
    "A7": {
        "sentence": (
            "After a sustained increase of the left-eye stimulus ends, the left "
            "percept "
            "falls below its baseline before recovering (a negative aftereffect)."
        ),
        "event": "test_delayed_multi_pulse",
        "control": "train_zero",
        "output": "left_percept",
        "window_template_units": [45.0, 48.0],
        "statistic": (
            "most negative left-percept contrast after the left pulse ends and before "
            "the right pulse starts"
        ),
    },
    "A8": {
        "sentence": (
            "A temporary contact reduction during the growth phase delays the epidemic "
            "peak rather than preventing it; infections rise again after contacts "
            "return "
            "to baseline."
        ),
        "event": "test_extended_reduction",
        "control": "train_zero",
        "window_template_units": [28.0, 60.0],
        "statistic": (
            "peak-time delay of the infectious fraction (event minus control) and the "
            "rise after contacts return"
        ),
    },
    "chemotaxis": {
        "sentence": (
            "During a sustained exponential increase in attractant, activity settles "
            "at "
            "a nearly constant level below its pre-stimulus value."
        ),
        "event": "test_ramp_up_r0p012",
        "control": "train_zero",
        "window_seconds": [350.0, 450.0],
        "statistic": (
            "mean activity contrast inside the ramp window, with its within-window SD"
        ),
    },
}
RULE = (
    "Compute the statistic from the forecasts of the event and its matched control. "
    "Match: "
    "same "
    f"sign as the reference and ratio to it within [{RATIO[0]}, {RATIO[1]}]. Sign "
    "only: "
    "same sign, "
    "ratio outside. Miss: opposite sign, an exact zero, or a magnitude below the "
    "negligible "
    f"threshold ({NEGLIGIBLE_SD} training SD) when the reference exceeds it. A "
    "reference "
    "below the "
    "threshold marks a weak design, counted separately. An extreme on the window "
    "boundary "
    "is "
    "censored. A failed forecast of either event is a failure, never omitted."
)


def _window(run: Run, system: System, spec: dict) -> np.ndarray:
    if "window_seconds" in spec:
        a, b = spec["window_seconds"]
    else:
        a, b = (system.scale * v for v in spec["window_template_units"])
    t = run.time
    return (t >= a - 1e-9) & (t < b - 1e-9) if b < t[-1] else (t >= a - 1e-9)


def statistic(
    system: System, run: Run, outputs: dict[str, np.ndarray] | None = None
) -> dict:
    """Reference (or forecast, via ``outputs``) value of the withheld statistic."""
    spec = DEFINITIONS[system.key]
    key = spec.get("output", system.hard[0])
    y = (outputs or run.outputs)[key]
    e, c = run.column(spec["event"]), run.column(spec["control"])
    contrast = y[e] - y[c]
    w = _window(run, system, spec)
    idx = np.flatnonzero(w)
    if system.key == "A8":
        delay = float(run.time[np.argmax(y[e])] - run.time[np.argmax(y[c])])
        release = int(idx[0])
        rise = float(y[e][release:].max() - y[e][release])
        return {
            "value": delay,
            "unit": system.time_unit,
            "rise_after_release": rise,
            "censored": bool(np.argmax(y[e]) == len(y[e]) - 1),
        }
    if system.key == "chemotaxis":
        part = contrast[w]
        return {
            "value": float(part.mean()),
            "within_window_sd": float(part.std()),
            "censored": False,
        }
    k = idx[np.argmin(contrast[w])]
    return {
        "value": float(contrast[k]),
        "time": float(run.time[k]),
        "censored": bool(k in (idx[0], idx[-1])),
    }


def evaluate(system: System, run: Run, manifest: list[Event]) -> dict:
    """Clean reference value with the definition and rule, for the private key."""
    spec = DEFINITIONS[system.key]
    key = spec.get("output", system.hard[0])
    train = [run.column(e.event_id) for e in manifest if e.split == "train"]
    sd = float(run.outputs[key][train].std())
    ref = statistic(system, run)
    scaled = ref["value"] / sd if system.key != "A8" else None
    return {
        **spec,
        "output": key,
        "reference": ref,
        "reference_in_training_sd": scaled,
        "weak_design": bool(scaled is not None and abs(scaled) < NEGLIGIBLE_SD),
        "rule": RULE,
        "in_prompt": False,
    }


def score(reference: dict, forecast: dict) -> str:
    """Apply the predeclared rule to reference and forecast statistics."""
    r, p = reference["value"], forecast["value"]
    if p == 0 or np.sign(p) != np.sign(r):
        return "miss"
    ratio = p / r
    return "match" if RATIO[0] <= ratio <= RATIO[1] else "sign_only"
