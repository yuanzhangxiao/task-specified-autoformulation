"""What each design should reveal, as sentences with separately scored components.

Withheld consequences appear in no prompt. Stated behaviours do appear in a prompt
and are checked here because a dependency graph cannot certify them, for example an
actual return toward baseline. The sentences are system-specific; every measurement
and rule is shared and lives in :mod:`scoring`.

Definitions, reference values and outcomes belong to the scoring side only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from autoformalism.benchmarks.expansion.events import Event
from autoformalism.benchmarks.expansion.scoring import (
    Claim,
    Component,
    Trace,
    reference_trace,
)
from autoformalism.benchmarks.expansion.simulate import Run
from autoformalism.benchmarks.expansion.submission import Contract
from autoformalism.benchmarks.expansion.systems import System

TIME = 0.2  # template time units: two knots
EPIDEMIC_TIME = 2.0  # template time units: 5 days
RAMP_WINDOW = {"window_knots": (350, 450)}
RAMP_LIMITS = {"drift_sd": 0.15, "scatter_sd": 0.05}

INPUTS = {  # key: (output phrase, input phrase)
    "A1": ("ADP", "F6P supply"),
    "A2": ("iodide", "the feed"),
    "A3": ("the voltage", "bias current"),
    "A4": ("the nutrient concentration", "nutrient supply"),
    "A5": ("X", "Y supply"),
    "A6": ("the photon number", "pumping"),
}


def _aftereffect(
    baseline: str = "pre_pulse", direction: str = "below"
) -> tuple[Component, ...]:
    """Size, timing and recovery after the input returns, plus the matched contrast.

    The first three use the run's own level, so a drifting predicted control cannot
    create or hide them. The last one uses the matched control on purpose.
    """
    own = {"baseline": baseline, "direction": direction}
    first = "aftereffect_size"
    return (
        Component(first, first, options=own),
        Component(
            "aftereffect_time", "aftereffect_time", "factor", "time", TIME, own, first
        ),
        Component("recovery_time", "recovery_time", "factor", "time", TIME, own, first),
        Component(
            "contrast_with_control", first, options=own | {"baseline": "control"}
        ),
    )


def _pulse_claims(system: System) -> tuple[Claim, ...]:
    """Isolated, longer and paired pulses for the one-input systems A1 to A6."""
    output, source = INPUTS[system.key]
    key, driver = system.hard[0], system.inputs[0].key
    if system.key == "A3":
        baseline, level, end = "zero", "zero", "settling at zero"
    else:
        baseline, level, end = "pre_pulse", "its pre-pulse level", "recovering"
    up = {
        "kind": "superposition",
        "sources": {driver: ("train_pulse_p1", "train_step_p1")},
    }
    down = {
        "kind": "superposition",
        "sources": {driver: ("train_pulse_m1", "train_step_m0p75")},
    }
    change = (Component("second_peak_change", "second_peak_change"),)
    return (
        Claim(
            "aftereffect",
            f"After a pulse of {source} returns to its nominal level, {output} falls "
            f"below {level} before {end}.",
            "test_amplitude_extrapolation",
            key,
            _aftereffect(baseline),
            up,
        ),
        Claim(
            "longer_pulse",
            f"After an increase of {source} longer than any training pulse ends, "
            f"{output} falls below {level} before {end}.",
            "challenge_long_pulse",
            key,
            _aftereffect(baseline),
            up,
        ),
        Claim(
            "longer_reduction",
            f"After a reduction of {source} longer than any training pulse ends, "
            f"{output} rises above {level} before {end}.",
            "challenge_long_reduction",
            key,
            _aftereffect(baseline, "above"),
            down,
        ),
        *(
            Claim(
                f"{name}_pair",
                f"The peak of {output} during the second of two equal pulses of "
                f"{source} separated by a {word} gap differs from the first.",
                f"challenge_pair_{name}",
                key,
                change,
                up,
            )
            for name, word in (("near", "short"), ("far", "long"))
        ),
    )


def _rivalry_claims() -> tuple[Claim, ...]:
    control = {
        "kind": "superposition",
        "sources": {
            "left_stimulus": ("train_left_pulse_p1", "train_left_step_p1"),
            "right_stimulus": ("train_right_pulse_m1", "train_right_step_p1"),
        },
    }
    sentence = (
        "After {} increase of the left-eye stimulus ends, the left percept falls below "
        "its baseline before recovering (a negative aftereffect)."
    )
    hold = {"knots": 100, "tail_knots": 50}
    return (
        Claim(
            "aftereffect",
            sentence.format("a long"),
            "challenge_left_long_pulse",
            "left_percept",
            _aftereffect(),
            control,
        ),
        Claim(
            "brief_aftereffect",
            sentence.format("a brief"),
            "challenge_left_brief_pulse",
            "left_percept",
            _aftereffect(),
            control,
        ),
        Claim(
            "interrupted_aftereffect",
            "Shortly after a sustained increase of the left-eye stimulus ends, the "
            "left percept is below its baseline.",
            "test_delayed_multi_pulse",
            "left_percept",
            (
                Component(
                    "sign_below_baseline",
                    "aftereffect_size",
                    "sign",
                    options={"segment": 0},
                ),
            ),
            control,
            note=(
                "Sign only. The right stimulus starts to change soon after the left "
                "pulse ends, so the complete minimum and the recovery are cut off."
            ),
        ),
        Claim(
            "adaptation",
            "Sustained perception of one stimulus weakens that perception.",
            "test_amplitude_extrapolation",
            "left_percept",
            (Component("decline_under_hold", "decline_under_hold", options=hold),),
            control,
            withheld=False,
        ),
        Claim(
            "cross_inhibition",
            "A stronger left stimulus lowers the right percept.",
            "test_amplitude_extrapolation",
            "right_percept",
            (Component("other_percept", "initial_drop", options={"knots": 200}),),
            control,
            withheld=False,
        ),
    )


def _epidemic_claims() -> tuple[Claim, ...]:
    parts = (
        Component("peak_delay", "peak_delay", "factor", "time", EPIDEMIC_TIME),
        Component("rise_after_release", "rise_after_release"),
    )
    sentence = (
        "A temporary contact reduction during the growth phase{} delays the epidemic "
        "peak rather than preventing it; infections rise again after contacts return "
        "to baseline."
    )
    control = {"kind": "moved_release", "source": "train_early_reduction"}
    return (
        Claim(
            "delayed_peak",
            sentence.format(""),
            "test_extended_reduction",
            "infectious_fraction",
            parts,
            control,
        ),
        Claim(
            "moved_release",
            sentence.format(", released at a new time,"),
            "challenge_moved_release",
            "infectious_fraction",
            parts,
            control,
        ),
    )


def _chemotaxis_claims() -> tuple[Claim, ...]:
    ramp, whole = RAMP_WINDOW, {"knots": None}  # to the end of the run
    return (
        Claim(
            "ramp_level",
            "During a sustained exponential increase in attractant, activity first "
            "drops and then settles at a nearly constant level below its pre-stimulus "
            "value.",
            "test_ramp_up_r0p012",
            "kinase_activity",
            (
                Component("initial_drop", "initial_drop", options={"knots": 130}),
                Component("level_during_ramp", "window_mean", options=ramp),
                Component(
                    "settled",
                    "unsteadiness",
                    "holds",
                    "fraction",
                    1.0,
                    ramp | RAMP_LIMITS,
                    "level_during_ramp",
                ),
                Component(
                    "contrast_with_control",
                    "window_mean",
                    options=ramp | {"baseline": "control"},
                ),
            ),
            {
                "kind": "rate_extrapolation",
                "sources": ("train_ramp_up_r0p004", "train_ramp_up_r0p008"),
            },
        ),
        Claim(
            "adaptation",
            "After a sustained increase in attractant, activity returns toward its "
            "pre-stimulus level.",
            "test_step_1000",
            "kinase_activity",
            (
                Component("initial_drop", "initial_drop", options=whole),
                Component(
                    "returned_fraction",
                    "returned_fraction",
                    "share",
                    "fraction",
                    0.1,
                    whole | {"tail_knots": 50},
                    "initial_drop",
                ),
            ),
            {"kind": "nearest", "source": "train_step_100"},
            withheld=False,
        ),
    )


def claims(system: System) -> tuple[Claim, ...]:
    """All scored sentences of one design."""
    if system.key in INPUTS:
        return _pulse_claims(system)
    return {
        "A7": _rivalry_claims,
        "A8": _epidemic_claims,
        "chemotaxis": _chemotaxis_claims,
    }[system.key]()


def reference(
    system: System, claim: Claim, run: Run, rows: list[Event], sd: float
) -> Trace:
    """Clean trace of one claim from a simulated held-out run."""
    values = {i: run.output(claim.output, i) for i in (claim.event, claim.control)}
    return reference_trace(system, claim, rows, values, run.time, sd)


def contract(
    system: System, run: Run, events: Iterable[str], outputs: Iterable[str]
) -> Contract:
    """What a forecast of these runs has to contain, under design identities."""
    events, outputs = list(events), list(outputs)
    return Contract(
        dict.fromkeys(events, run.time),
        {e: {k: float(run.output(k, e)[0]) for k in outputs} for e in events},
        {k: system.quantity(k).domain for k in outputs},
    )


def from_json(record: Mapping) -> Claim:
    """Inverse of :func:`as_json`; further fields of the record are ignored."""
    keys = {f: f for f in ("measure", "rule", "unit", "negligible", "options")}
    parts = tuple(
        Component(
            key=c["component"],
            requires=c["requires"],
            **{k: c[v] for k, v in keys.items()},
        )
        for c in record["components"]
    )
    names = ("sentence", "event", "output", "simple_control", "withheld", "control")
    return Claim(
        key=record["claim"],
        components=parts,
        note=record["note"],
        **{k: record[k] for k in names},
    )


def as_json(claim: Claim) -> dict:
    """Definition for the private key."""
    return {
        "claim": claim.key,
        "sentence": claim.sentence,
        "withheld": claim.withheld,
        "event": claim.event,
        "control": claim.control,
        "output": claim.output,
        "note": claim.note,
        "simple_control": dict(claim.simple_control),
        "components": [
            {
                "component": c.key,
                "measure": c.measure,
                "rule": c.rule,
                "unit": c.unit,
                "negligible": c.negligible,
                "options": dict(c.options),
                "requires": c.requires,
            }
            for c in claim.components
        ],
    }
