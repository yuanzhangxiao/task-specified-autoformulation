"""What each clause states, what its graph reading covers and what training can show.

A directed route in a model is not the behaviour that the sentence describes. This
module keeps four things apart for every clause: the formal predicate, the further
conditions that the text itself states, training contrasts that can contradict a
model, and what must stay unresolved.

* Only conditions that the sentence states are listed. A fact that training shows but
  the text does not mention is kept under ``beyond``; missing it is a forecast error,
  not a violated clause.
* Hidden states can be renamed, rescaled or flipped, so a sign is only stated for a
  whole route between measured quantities.
* A contrast compares two training runs. A model that contradicts one is wrong about
  the response. A model that passes is not thereby identified.

The contrasts use training events only and hold no withheld consequence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from autoformalism.benchmarks.expansion.events import (
    Event,
    clock,
    event_knots,
    segments,
    training,
)
from autoformalism.benchmarks.expansion.scoring import (
    NEGLIGIBLE_SD,
    RATIO,
    RECOVERY_BAND_SD,
    TIE_SD,
    size_outcome,
)
from autoformalism.benchmarks.expansion.systems import System
from autoformalism.benchmarks.expansion.text import formal_reading
from autoformalism.research import formal_contract
from autoformalism.research.formal_task import Task

LATE_KNOTS = 50  # the end of a run, 5 template units
TIME_KNOTS = 2  # times this close always agree


@dataclass(frozen=True)
class Contrast:
    """One comparison of two training runs, named without the ``train_`` prefix."""

    key: str
    shows: str  # what the comparison shows in the true system
    event: str
    control: str
    output: str
    measure: str
    options: Mapping = field(default_factory=dict)


@dataclass(frozen=True)
class Condition:
    """One thing that the sentence states beyond a directed route."""

    says: str
    kind: str  # response | sign | exclusive | scaling | balance | gain | ... | identity
    equations: str  # what to look for in fitted equations
    contrasts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Clause:
    """One bullet of the public prompt with everything it does and does not settle."""

    sentence: int  # position in ``System.clause_named``
    requirements: tuple[int, ...]  # positions in ``System.requirements``
    conditions: tuple[Condition, ...]
    unresolved: str
    beyond: str = ""
    beyond_contrasts: tuple[str, ...] = ()


# ---------------------------------------------------------------------- the clauses
NOT_DECIDABLE = "none in the equations; it needs the extra sensor of the easy tier"


def _order(output: str, words: str) -> Contrast:
    return Contrast(
        "order",
        f"equal inputs, different {words} starts: the order of the runs reverses",
        "initial_output_a",
        "initial_output_b",
        output,
        "reversal",
    )


def _rise(output: str, words: str, source: str) -> Contrast:
    return Contrast(
        "rise",
        f"{source} raised and held: {words} rises",
        "step_p1",
        "zero",
        output,
        "extreme",
        {"direction": 1},
    )


def _pool(source: str, output: str, pool: str) -> tuple[Clause, ...]:
    """The two input-fed pools share one sentence structure."""
    return (
        Clause(
            0,
            (0,),
            (
                Condition(
                    f"The {source} contributes to {output} through the pool, read as: "
                    "raises it.",
                    "sign",
                    f"{source} → hidden quantity → {output} has a positive product of "
                    "effects",
                    ("rise",),
                ),
                Condition(f"The pool is {pool}.", "identity", NOT_DECIDABLE),
            ),
            f"{pool} as the identity of the hidden quantity, and the number of hidden "
            f"quantities. A further direct effect of the {source}: the text does not "
            "exclude one.",
            f"A hidden quantity also responds to {output}.",
            ("order",),
        ),
    )


CONTRASTS: dict[str, tuple[Contrast, ...]] = {
    "A1": (_rise("ADP", "ADP", "supply"), _order("ADP", "ADP")),
    "A2": (_order("iodide", "iodide"),),
    "A3": (
        _order("voltage", "voltage"),
        Contrast(
            "full_return",
            "bias raised and held: difference from the old voltage that remains",
            "step_p1",
            "zero",
            "voltage",
            "remainder",
            {"direction": 1, "first": True},
        ),
    ),
    "A4": (_order("nutrient", "nutrient"),),
    "A5": (_rise("X", "X", "supply"), _order("X", "X")),
    "A6": (
        _rise("photon_number", "the photon number", "pump"),
        Contrast(
            "holds_at_first",
            "photon number displaced at rest: change over the first interval, which "
            "would be about 10% if only the loss acted",
            "initial_output_a",
            "zero",
            "photon_number",
            "first_change",
        ),
        _order("photon_number", "photon"),
    ),
    "A7": (
        *(
            Contrast(
                f"{side}_adapts",
                f"{side} stimulus raised and held: share of the {side} percept's rise "
                "that is lost again",
                f"{side}_step_p1",
                "zero",
                f"{side}_percept",
                "returned",
                {"direction": 1},
            )
            for side in ("left", "right")
        ),
        *(
            Contrast(
                f"{side}_own",
                f"equal stimuli, only the {side} start differs: the {side} percept "
                "crosses the undisturbed run",
                f"initial_output_{letter}",
                "zero",
                f"{side}_percept",
                "reversal",
            )
            for side, letter in (("left", "a"), ("right", "b"))
        ),
        Contrast(
            "left_to_right",
            "equal stimuli, left start raised: the right percept falls",
            "initial_output_a",
            "zero",
            "right_percept",
            "extreme",
            {"direction": -1},
        ),
        Contrast(
            "right_to_left",
            "equal stimuli, right start lowered: the left percept rises",
            "initial_output_b",
            "zero",
            "left_percept",
            "extreme",
            {"direction": 1},
        ),
    ),
    "A8": (
        Contrast(
            "stage",
            "contacts raised: second reading of the response over the first, near 7 "
            "through one stage and near 3 with a direct term",
            "step_p1",
            "zero",
            "infectious_fraction",
            "early_ratio",
            {"direction": 1},
        ),
        Contrast(
            "scaling",
            "growth of the first effect of extra contact from day 20 to day 60, which "
            "is zero if contacts only add to a rate",
            "step_p1",
            "zero",
            "infectious_fraction",
            "effect_growth",
            {"direction": 1, "later": "late_increase"},
        ),
        Contrast(
            "more",
            "contacts raised and held: more infections at first",
            "step_p1",
            "zero",
            "infectious_fraction",
            "extreme",
            {"direction": 1, "first": True},
        ),
        Contrast(
            "fewer",
            "contacts still raised: later fewer infections than without the rise",
            "step_p1",
            "zero",
            "infectious_fraction",
            "extreme",
            {"direction": -1, "after": 1},
        ),
    ),
    "chemotaxis": (
        Contrast(
            "drop",
            "attractant raised to 100 uM and held: activity drops at once",
            "step_100",
            "zero",
            "kinase_activity",
            "extreme",
            {"direction": -1},
        ),
        Contrast(
            "return",
            "attractant still at 100 uM: share of the drop undone at the end",
            "step_100",
            "zero",
            "kinase_activity",
            "returned",
            {"direction": -1},
        ),
        Contrast(
            "settling",
            "attractant still at 100 uM: back within 0.05 SD of the old level for good",
            "step_100",
            "zero",
            "kinase_activity",
            "settled",
            {"direction": -1},
        ),
        Contrast(
            "rebound",
            "attractant removed after 300 s: activity overshoots its old level",
            "adapt_then_remove_100",
            "zero",
            "kinase_activity",
            "extreme",
            {"direction": 1, "after_return": True},
        ),
    ),
}

CLAUSES: dict[str, tuple[Clause, ...]] = {
    "A1": _pool("F6P supply", "ADP", "F6P"),
    "A2": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "The hidden level responds to iodide.",
                    "response",
                    "the rate of a hidden quantity depends on iodide; dependence on "
                    "the feed alone is not enough",
                    ("order",),
                ),
                Condition(
                    "It removes iodide.",
                    "sign",
                    "iodide → hidden quantity → iodide has a negative product of "
                    "effects",
                    ("order",),
                ),
                Condition("The level is chlorite.", "identity", NOT_DECIDABLE),
            ),
            "Chlorite as the identity. The sign of either link alone, since only their "
            "product is fixed. A further direct effect of the feed on the hidden "
            "quantity: the text does not exclude one.",
        ),
    ),
    "A3": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "The hidden quantity accumulates over time.",
                    "accumulation",
                    "a hidden quantity without a decay term of its own",
                    ("full_return",),
                ),
                Condition(
                    "It opposes the bias current's effect on the voltage.",
                    "sign",
                    "voltage → hidden quantity → voltage has a negative product of "
                    "effects",
                    ("order", "full_return"),
                ),
                Condition("It is the junction phase.", "identity", NOT_DECIDABLE),
            ),
            "A leak too slow to show within one run. The periodic dependence on phase: "
            "in training the phase stays within 0.45 rad of rest.",
        ),
    ),
    "A4": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "Nutrient consumption depends on the hidden level.",
                    "response",
                    "the removal term of nutrient contains a hidden quantity",
                    ("order",),
                ),
                Condition(
                    "That consumption depletes the level.",
                    "balance",
                    "the same term, up to a constant yield, is subtracted from the "
                    "hidden balance",
                    ("order",),
                ),
                Condition("The level is oxygen.", "identity", NOT_DECIDABLE),
            ),
            "Oxygen as the identity. One shared flux versus two terms that happen to "
            "match: only the equations or measured oxygen can tell.",
        ),
    ),
    "A5": _pool("Y supply", "X", "Y"),
    "A6": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "Pumping raises a population that increases the photon number.",
                    "sign",
                    "pump → hidden quantity → photon number has a positive product of "
                    "effects",
                    ("rise",),
                ),
                Condition(
                    "The population amplifies the photon number.",
                    "gain",
                    "the hidden quantity multiplies the photon number instead of "
                    "adding to its rate",
                    ("holds_at_first",),
                ),
                Condition("It is the excited atoms.", "identity", NOT_DECIDABLE),
            ),
            "The excited atoms as the identity. The sign of either link alone. A "
            "further direct effect of the pump: the text does not exclude one.",
            "A hidden quantity also responds to the photon number.",
            ("order",),
        ),
    ),
    "A7": (
        Clause(
            0,
            (0, 1),
            (
                Condition(
                    "Perception itself drives the adaptation.",
                    "response",
                    "for each eye, a hidden quantity depends on the percept, not only "
                    "on the stimulus",
                    ("left_own", "right_own"),
                ),
                Condition(
                    "Sustained perception weakens that perception.",
                    "sign",
                    "for each eye, percept → hidden quantity → percept has a negative "
                    "product of effects",
                    ("left_adapts", "right_adapts"),
                ),
            ),
            "A separate adaptation state per eye versus one slow quantity that both "
            "percepts share. The graph reading asks for a history of the stimulus "
            "only, which the percept itself can carry.",
        ),
        Clause(
            1,
            (2, 3),
            (
                Condition(
                    "The influence is inhibitory in both directions.",
                    "sign",
                    "the effect of each percept on the rate of the other is negative "
                    "at every training point; report both directions",
                    ("left_to_right", "right_to_left"),
                ),
            ),
            "Direct inhibition versus inhibition through an unmeasured quantity.",
        ),
    ),
    "A8": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "Transmission is scaled by the contact level.",
                    "scaling",
                    "the contact level multiplies transmission instead of adding to a "
                    "rate",
                    ("scaling",),
                ),
                Condition(
                    "It enters the infectious population only after incubation.",
                    "exclusive",
                    "no contact term in the infectious rate: with every hidden "
                    "quantity held on its undisturbed path, contacts change nothing",
                    ("stage",),
                ),
                Condition(
                    "Transmission declines as susceptibles are depleted.",
                    "balance",
                    "a hidden source multiplies transmission and is used up by it",
                    ("more", "fewer"),
                ),
            ),
            "A direct term too small to show in the first readings. The exposed and "
            "susceptible fractions as identities. Depletion versus another delayed "
            "negative feedback, such as a change in behaviour.",
        ),
    ),
    "chemotaxis": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "An internal state compensates the change gradually.",
                    "sign",
                    "attractant → hidden quantity → activity opposes the direct effect "
                    "of attractant and is slower",
                    ("drop", "rebound"),
                ),
                Condition(
                    "Activity returns toward its pre-stimulus level.",
                    "return",
                    "a property of the response; no graph certifies it",
                    ("return", "settling"),
                ),
            ),
            "Methylation as the identity. Whether the state responds to activity or to "
            "the attractant itself. An exact return: the text says toward.",
        ),
    ),
}


# ----------------------------------------------------------------------- measurements
@dataclass(frozen=True)
class Pair:
    """Difference of two runs in training SDs, with the landmarks of its schedule."""

    difference: np.ndarray
    time: np.ndarray
    onset: int  # first knot with another input, or the start of the run
    returned: int  # first knot after which the inputs agree to the end
    change: float  # size of the input change at its onset
    later: Pair | None = None  # the same kind of change at a later onset


Reading = tuple[float | None, int | None]  # a value and the knot where it occurs


def _from(p: Pair, o: Mapping) -> int:
    return p.returned if o.get("after_return") else p.onset


def extreme(p: Pair, o: Mapping) -> Reading:
    """Largest difference in one direction, and when it is first reached.

    A saturated response stays at its extreme. Its time is therefore the first knot
    within the tie tolerance, not the position of the numerical maximum, which
    rounding could move anywhere along the plateau. With ``first``, the first visible
    response must have this direction. With ``after``, the search starts where a
    visible response in the other direction has peaked.
    """
    k = _from(p, o)
    if "after" in o:
        value, k = extreme(p, {"direction": o["after"]})
        if o["after"] * value < NEGLIGIBLE_SD:
            return None, None
    part = o["direction"] * p.difference[k:]
    visible = np.flatnonzero(np.abs(part) >= NEGLIGIBLE_SD)
    if o.get("first") and len(visible) and part[visible[0]] < 0:
        return None, None
    top = part.max()
    return float(o["direction"] * top), k + int(np.argmax(part >= top - TIE_SD))


def reversal(p: Pair, o: Mapping) -> Reading:
    """Largest difference against the order of the two starts."""
    return extreme(p, {"direction": -np.sign(p.difference[0])})


def _answers(p: Pair, o: Mapping) -> bool:
    """Does the output respond at all in the stated direction?"""
    value = extreme(p, o)[0]
    return value is not None and o["direction"] * value >= NEGLIGIBLE_SD


def _late(p: Pair) -> float:
    return float(p.difference[-LATE_KNOTS:].mean())


def remainder(p: Pair, o: Mapping) -> Reading:
    """Mean difference over the last knots, while the input is still changed.

    Nothing has returned if there was no response, so a constant output has no value.
    """
    return (_late(p) if _answers(p, o) else None), None


def returned(p: Pair, o: Mapping) -> Reading:
    """Share of the largest response that is undone at the end of a held input."""
    late = remainder(p, o)[0]
    return (None if late is None else 1.0 - late / extreme(p, o)[0]), None


def settled(p: Pair, o: Mapping) -> Reading:
    """Time from the change to the last entry into the recovery band."""
    if not _answers(p, o):
        return None, None
    knot = extreme(p, o)[1]
    outside = np.flatnonzero(np.abs(p.difference[knot:]) > RECOVERY_BAND_SD)
    k = knot + (int(outside[-1]) + 1 if len(outside) else 0)
    if k >= len(p.time):
        return None, None
    return float(p.time[k] - p.time[_from(p, o)]), None


def early_ratio(p: Pair, o: Mapping) -> Reading:
    """Second reading of the response over its first.

    The input ramps over one interval and then stays. A direct term in the rate gives
    1/2 and 3/2 of one interval's effect, a ratio of 3. A route through one hidden
    quantity gives 1/6 and 7/6, a ratio of 7. The ratio of two readings says nothing
    about their sign or size, so both must have the stated sign, and the response must
    become visible later.
    """
    first, second = p.difference[p.onset : p.onset + 2]
    if not _answers(p, o) or min(o["direction"] * first, o["direction"] * second) <= 0:
        return None, None
    return float(second / first), None


def first_change(p: Pair, o: Mapping) -> Reading:
    """Relative change of a displaced start over the first interval.

    The displacement has to be gone at the end; an output that never moves has no
    value.
    """
    gone = abs(_late(p)) < NEGLIGIBLE_SD
    return (float(p.difference[1] / p.difference[0] - 1.0) if gone else None), None


def effect_growth(p: Pair, o: Mapping) -> Reading:
    """Growth of the early effect per unit input from one onset to a later one.

    Both effects need the stated sign, and both responses must become visible.
    """
    pairs = (p, p.later)
    early, late = (q.difference[q.onset + 1] / q.change for q in pairs)
    signs = min(o["direction"] * early, o["direction"] * late)
    if signs <= 0 or not all(_answers(q, o) for q in pairs):
        return None, None
    return float(late / early - 1.0), None


@dataclass(frozen=True)
class Measure:
    """How a reading is taken, in which unit, and when a model agrees with it."""

    read: Callable[[Pair, Mapping], Reading]
    unit: str  # SD | share | ratio | time
    rule: str  # factor: sign and size; share; within: at most the limit; above
    limit: float


MEASURES = {
    "extreme": Measure(extreme, "SD", "factor", NEGLIGIBLE_SD),
    "reversal": Measure(reversal, "SD", "factor", NEGLIGIBLE_SD),
    "remainder": Measure(remainder, "SD", "within", NEGLIGIBLE_SD),
    "returned": Measure(returned, "share", "share", 0.1),
    "settled": Measure(settled, "time", "factor", 0.0),
    "early_ratio": Measure(early_ratio, "ratio", "above", 5.0),
    "first_change": Measure(first_change, "share", "within", 0.02),
    "effect_growth": Measure(effect_growth, "share", "factor", 0.1),
}


def _pair(
    system: System, curves: Callable, c: Contrast, event: str, sd: Mapping
) -> Pair | None:
    """One comparison, or None if either run has no valid curve."""
    lookup: dict[str, Event] = {e.event_id: e for e in training(system)}
    first, second = (lookup[f"train_{n}"] for n in (event, c.control))
    a, b = (curves(e.event_id, c.output) for e in (first, second))
    if a is None or b is None:
        return None
    ranges = segments(system, first, second)
    onset, end = (ranges[0][0], ranges[-1][1]) if ranges else (0, 0)
    change = (event_knots(system, first) - event_knots(system, second))[:, onset]
    size = float(change[np.argmax(change != 0)])
    return Pair((a - b) / sd[c.output], clock(system), onset, end, size)


def readings(system: System, curves: Callable, sd: Mapping[str, float]) -> list[dict]:
    """Read every contrast of one system from any set of training curves.

    ``curves(event_id, output)`` returns an array under design names, or None for a run
    without a valid forecast. The same function therefore serves the clean data and a
    model's replay of the 16 training runs.
    """
    out = []
    for c in CONTRASTS[system.key]:
        measure, pair = MEASURES[c.measure], _pair(system, curves, c, c.event, sd)
        if "later" in c.options:
            later = _pair(system, curves, c, c.options["later"], sd)
            pair = replace(pair, later=later) if pair and later else None
        value, knot = measure.read(pair, c.options) if pair else (None, None)
        since = None
        if knot is not None:
            since = float(pair.time[knot] - pair.time[_from(pair, c.options)])
        out.append(
            {
                "system": system.key,
                "contrast": c.key,
                "available": pair is not None,
                "value": value,
                "unit": measure.unit,
                "time_since_change": since,
            }
        )
    return out


# ----------------------------------------------------------------- truth and replay
def informative(contrast: Contrast, reading: Mapping) -> bool:
    """Does the true system itself show what the contrast asks?"""
    m, value = MEASURES[contrast.measure], reading["value"]
    if value is None:
        return False
    if m.rule == "within":
        return abs(value) <= m.limit
    if m.rule == "above":
        return value > m.limit
    wanted = contrast.options.get("direction") if m.unit == "SD" else 1
    return abs(value) > m.limit and (wanted is None or np.sign(value) == wanted)


def compare(system: System, truth: list[dict], replay: list[dict]) -> list[dict]:
    """Set a replay beside the truth. Its reading and its timing are judged apart."""
    knot = float(clock(system)[1])
    out = []
    pairs = zip(CONTRASTS[system.key], truth, replay, strict=True)
    for c, a, b in pairs:
        m, size, timing = MEASURES[c.measure], None, None
        p, r = b["value"], a["value"]
        if not informative(c, a):
            size = "not_scored"
        elif not b["available"]:
            size = "failure"
        elif p is None:
            size = "miss"
        elif m.rule == "within":
            size = "match" if abs(p) <= m.limit else "miss"
        elif m.rule == "above":
            size = "match" if p > m.limit else "miss"
        else:
            size = size_outcome(p, r, m.limit, m.rule == "share")
        s, t = a["time_since_change"], b["time_since_change"]
        if s is not None and size in ("match", "sign_only"):
            near = abs(t - s) <= TIME_KNOTS * knot * (1 + 1e-9)
            alike = s > 0 and RATIO[0] <= t / s <= RATIO[1]
            timing = "match" if near or alike else "miss"
        out.append(
            {
                "system": system.key,
                "contrast": c.key,
                "truth": r,
                "replay": p,
                "unit": m.unit,
                "truth_time": s,
                "replay_time": t,
                "size": size,
                "timing": timing,
            }
        )
    return out


def verdicts(system: System, compared: list[dict]) -> list[dict]:
    """What a replay does to each condition that the text states.

    ``contradicted``: an effect is absent or reversed, or a run has no valid forecast.
    ``direction only``: every sign is right, but a size or time is clearly off.
    ``not contradicted`` is the best that responses can earn. An identity is never
    testable from them.
    """
    found = {r["contrast"]: r for r in compared}
    out = []
    for c in CLAUSES[system.key]:
        for x in c.conditions:
            rows = [found[k] for k in x.contrasts if found[k]["size"] != "not_scored"]
            sizes = {r["size"] for r in rows}
            late = any(r["timing"] == "miss" for r in rows)
            if not rows:
                verdict = "not testable"
            elif sizes & {"miss", "failure"}:
                verdict = "contradicted"
            else:
                exact = sizes == {"match"} and not late
                verdict = "not contradicted" if exact else "direction only"
            out.append(
                {
                    "system": system.key,
                    "sentence": c.sentence,
                    "kind": x.kind,
                    "says": x.says,
                    "contrasts": list(x.contrasts),
                    "verdict": verdict,
                }
            )
    return out


# ------------------------------------------------------------------------ the table
def predicate(system: System, clause: Clause) -> list[str]:
    """The formal requirements that the frozen interface receives for one clause."""
    rows = [system.requirements[i] for i in clause.requirements]
    return [f"{kind}({source} → {target})" for kind, source, target in rows]


def audit(system: System) -> dict:
    """Design record of the clauses, with the search's own extra assumptions."""
    task = Task.model_validate(formal_reading(system, "named", "hard"))
    contract = formal_contract.construction(task)
    return {
        "clauses": [
            {
                "text": system.clause_named[c.sentence],
                "formal_predicate": predicate(system, c),
                "conditions_stated_by_the_text": [
                    {
                        "says": x.says,
                        "kind": x.kind,
                        "check_in_equations": x.equations,
                        "training_contrasts": list(x.contrasts),
                    }
                    for x in c.conditions
                ],
                "must_stay_unresolved": c.unresolved,
                "shown_by_training_but_not_stated": c.beyond,
            }
            for c in CLAUSES[system.key]
        ],
        "extra_search_assumptions": list(dict.fromkeys(contract["assumptions"])),
        "requirements_same_in_every_tier_and_rendering": True,
    }
