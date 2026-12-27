"""What each clause states, what its graph reading covers and what training can show.

A directed route in a model is not the behaviour that the sentence describes, and the
behaviour is not the mechanism either. For every condition that a sentence states, this
module therefore keeps three findings apart and never merges them:

* **equations**: what to look for in a fitted model. The check is made elsewhere.
* **behaviour**: training contrasts, each a comparison of two training runs. A model
  that fails one gives a wrong response. That refutes the fitted prediction. It neither
  shows that the model lacks the mechanism nor refutes the mechanism it implements, and
  a model that agrees is not thereby identified. Without a valid replay there is no
  evidence at all.
* **unresolved**: what neither can settle.

**Stated conditions are obligations; stronger readings are not.** A condition is worded
as weakly as the sentence allows. What a careful reader might add, such as the sign of a
loop, a missing leak or a proportional gain, is listed apart as a stronger reading. A
model that lacks it has not broken the sentence. A fact that training shows but the text
does not mention at all is kept under ``beyond``. Hidden states can be renamed, rescaled
or flipped, so a sign is only given for a whole route between measured quantities.

**A contrast stands beside a stated condition only if every usual form of that condition
can show the effect with suitable parameters.** Otherwise a model could do all that the
sentence says and still fail. The reversal in A4 is such a case: a consumption that only
grows with nutrient forms a positive loop, and then two runs never change their order.

**An effect counts from half of the true one.** The limit of 0.05 SD says which true
effects are large enough to be asked about. A replay agrees from half to twice the true
size, differs outside, and fails if the effect is absent, reversed or both below half of
the true one and below 0.05 SD.

The contrasts use training events only and hold no withheld consequence. Several
contrasts share a run, so counts describe a replay and are not independent trials.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

import numpy as np

from autoformalism.benchmarks.expansion.events import (
    Event,
    clock,
    event_knots,
    segments,
    training,
)
from autoformalism.benchmarks.expansion.scoring import (
    CLOSE,
    NEGLIGIBLE_SD,
    RATIO,
    RECOVERY_BAND_SD,
    RECOVERY_DWELL_KNOTS,
    TIE_SD,
    farthest,
    size_outcome,
)
from autoformalism.benchmarks.expansion.submission import Submission
from autoformalism.benchmarks.expansion.systems import System
from autoformalism.benchmarks.expansion.text import formal_reading
from autoformalism.research import formal_contract
from autoformalism.research.formal_task import Task

LATE_KNOTS = 50  # the end of a run, 5 template units
# An early reading uses nothing later than this after the onset. Training pulses last at
# least 40 knots, so a pulse and a step with the same onset are one run until then.
EARLY_KNOTS = 39
TIME_KNOTS = 2  # times this close always agree
ACCURACY_SD = 1e-3  # numerical error assumed for a forecast that states none


@dataclass(frozen=True)
class Contrast:
    """One comparison of two training runs, named without the ``train_`` prefix.

    A contrast reads the difference to its control. With ``old_level`` the sentence is
    about the run's own earlier level, for example a return to it. The same reading is
    then also taken from that level, because a predicted control can drift.
    """

    key: str
    shows: str  # what the comparison shows in the true system
    event: str
    control: str
    output: str
    measure: str
    options: Mapping = field(default_factory=dict)
    old_level: bool = False


@dataclass(frozen=True)
class Condition:
    """One thing that the sentence states, or that a stronger reading of it adds."""

    says: str
    kind: str  # one word for the table
    equations: str  # what to look for in fitted equations
    contrasts: tuple[str, ...] = ()  # none if no response can speak to it alone


@dataclass(frozen=True)
class Clause:
    """One bullet of the public prompt with everything it does and does not settle."""

    sentence: int  # position in ``System.clause_named``
    requirements: tuple[int, ...]  # positions in ``System.requirements``
    conditions: tuple[Condition, ...]  # stated by the sentence, worded weakly
    stronger: tuple[Condition, ...]  # not stated; no obligation
    unresolved: str
    beyond: str = ""
    beyond_contrasts: tuple[str, ...] = ()


# ---------------------------------------------------------------------- the clauses
NOT_DECIDABLE = "none in the equations; it needs the extra sensor of the easy tier"
REVERSES = (
    "Two runs with different starts reverse their order, which a hidden quantity that "
    "responds to {} can cause."
)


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
                    f"The {source} contributes to {output} through a pool that evolves "
                    "over time.",
                    "route",
                    f"a route from the {source} through at least one hidden quantity "
                    f"to {output}",
                ),
                Condition(f"The pool is {pool}.", "identity", NOT_DECIDABLE),
            ),
            (
                Condition(
                    f"More {source} means more {output}.",
                    "sign",
                    f"{source} → hidden quantity → {output} has a positive product of "
                    "effects",
                    ("rise",),
                ),
            ),
            f"{pool} as the identity of the hidden quantity, and the number of hidden "
            f"quantities. A further direct effect of the {source}: the text does not "
            "exclude one.",
            REVERSES.format(output),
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
            "bias raised and held: change of the voltage that remains at the end",
            "step_p1",
            "zero",
            "voltage",
            "remainder",
            {"direction": 1, "first": True},
            old_level=True,
        ),
    ),
    "A4": (_order("nutrient", "nutrient"),),
    "A5": (_rise("X", "X", "supply"), _order("X", "X")),
    "A6": (
        _rise("photon_number", "the photon number", "pump"),
        Contrast(
            "holds_at_first",
            "photon number displaced at rest: change over the first interval. It is "
            "about 10% if only the loss acts, and none if a gain in proportion to the "
            "photon number balances the loss",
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
                old_level=True,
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
            "contacts raised: how gradually infections respond, as the second reading "
            "over the first (this cannot decide whether a bypass exists)",
            "step_p1",
            "zero",
            "infectious_fraction",
            "early_ratio",
            {"direction": 1},
        ),
        Contrast(
            "scaling",
            "growth of the first effect of extra contact from day 20 to day 60 (this "
            "cannot show that contacts multiply transmission: an input that only adds "
            "to a rate can grow as much)",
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
            old_level=True,
        ),
        Contrast(
            "settling",
            "attractant still at 100 uM: the drop is undone to within 0.05 SD, with at "
            "least 100 s left to see that it stays so",
            "step_100",
            "zero",
            "kinase_activity",
            "settled",
            {"direction": -1},
            old_level=True,
        ),
        Contrast(
            "rebound",
            "attractant removed after 300 s: activity overshoots",
            "adapt_then_remove_100",
            "zero",
            "kinase_activity",
            "extreme",
            {"direction": 1, "after_return": True},
            old_level=True,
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
                    "An internal level evolves over time in response to iodide.",
                    "response",
                    "the rate of a hidden quantity depends on iodide; dependence on "
                    "the feed alone is not enough",
                ),
                Condition(
                    "That level removes iodide.",
                    "removal",
                    "the iodide balance has a loss term that changes with the hidden "
                    "quantity. The sign of this link alone means nothing, because a "
                    "hidden quantity can be flipped",
                ),
                Condition("The level is chlorite.", "identity", NOT_DECIDABLE),
            ),
            (
                Condition(
                    "Iodide raises the level that removes it.",
                    "negative feedback",
                    "iodide → hidden quantity → iodide has a negative product of "
                    "effects",
                    ("order",),
                ),
            ),
            "Chlorite as the identity. In which direction iodide acts on the level: "
            "the text only says that the level responds. A further direct effect of "
            "the feed on the hidden quantity: the text does not exclude one.",
        ),
    ),
    "A3": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "An internal quantity accumulates over time.",
                    "accumulation",
                    "a hidden quantity builds up over time from the bias current or "
                    "from the voltage; a leak is not excluded",
                ),
                Condition(
                    "It opposes the bias current's effect on the voltage.",
                    "opposition",
                    "the route from the bias current over the hidden quantity to the "
                    "voltage, directly or through the voltage itself, acts against the "
                    "direct effect of the bias current",
                ),
                Condition("It is the junction phase.", "identity", NOT_DECIDABLE),
            ),
            (
                Condition(
                    "It is the integral of the voltage, without a leak.",
                    "pure integral",
                    "a hidden quantity whose rate follows the voltage and has no decay "
                    "term of its own",
                    ("full_return",),
                ),
                Condition(
                    "The voltage feeds back on itself through it.",
                    "negative feedback",
                    "voltage → hidden quantity → voltage has a negative product of "
                    "effects",
                    ("order",),
                ),
            ),
            "How much of the opposition the text asks for: it holds already if a part "
            "of the voltage's rise is undone. A leak too slow to show within one run. "
            "The periodic dependence on phase: in training the phase stays within 0.45 "
            "rad of rest.",
        ),
    ),
    "A4": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "Nutrient consumption depends on an internal level that evolves "
                    "over time.",
                    "response",
                    "the loss term of nutrient contains a hidden quantity",
                ),
                Condition(
                    "That consumption depletes the level.",
                    "depletion",
                    "consumption of nutrient lowers the hidden quantity",
                ),
                Condition("The level is oxygen.", "identity", NOT_DECIDABLE),
            ),
            (
                Condition(
                    "One flux is taken from both.",
                    "shared flux",
                    "the same term, up to a constant yield, is subtracted from the "
                    "nutrient balance and from the hidden balance",
                ),
            ),
            "Oxygen as the identity. One shared flux versus two terms that happen to "
            "match: only the equations or measured oxygen can tell.",
            "Two runs with different starts reverse their order. If consumption only "
            "grows with nutrient and with the level, the loop is positive and the "
            "order stays. The reversal therefore points to a consumption that falls at "
            "high nutrient.",
            ("order",),
        ),
    ),
    "A5": _pool("Y supply", "X", "Y"),
    "A6": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "Pumping raises a population that evolves over time and increases "
                    "the photon number.",
                    "sign",
                    "pump → hidden quantity → photon number has a positive product of "
                    "effects",
                    ("rise",),
                ),
                Condition(
                    "The population amplifies the photon number.",
                    "gain",
                    "the effect of the hidden quantity on the photon rate grows with "
                    "the photon number; a product is one such form, a saturating gain "
                    "another",
                ),
                Condition("It is the excited atoms.", "identity", NOT_DECIDABLE),
            ),
            (
                Condition(
                    "The gain is proportional to the photon number.",
                    "proportional gain",
                    "the photon rate contains the plain product of the hidden quantity "
                    "and the photon number, and a loss proportional to the photon "
                    "number",
                    ("holds_at_first",),
                ),
            ),
            "The excited atoms as the identity. The sign of either link alone. A "
            "further direct effect of the pump: the text does not exclude one. Whether "
            "a model that misses the first change has a wrong gain or another wrong "
            "term.",
            REVERSES.format("the photon number"),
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
                    "for each eye apart, a hidden quantity depends on the percept, "
                    "not only on the stimulus",
                    ("left_own", "right_own"),
                ),
                Condition(
                    "Sustained perception weakens that perception.",
                    "sign",
                    "for each eye apart, percept → hidden quantity → percept has a "
                    "negative product of effects",
                    ("left_adapts", "right_adapts"),
                ),
            ),
            (
                Condition(
                    "Each eye has an adaptation state of its own.",
                    "separate states",
                    "two hidden quantities, each driven by one percept only",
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
                    "Each percept inhibits the other.",
                    "sign",
                    "for each direction apart, the route from one percept to the other "
                    "has a negative product of effects, directly or through a hidden "
                    "quantity",
                    ("left_to_right", "right_to_left"),
                ),
            ),
            (
                Condition(
                    "The inhibition is direct.",
                    "direct",
                    "the rate of each percept falls with the other percept at every "
                    "training point, with no hidden quantity in between",
                ),
            ),
            "Direct inhibition versus inhibition through an unmeasured quantity. How "
            "strong either direction is meant to be.",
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
                    "It enters the infectious population after an incubation stage.",
                    "delay",
                    "a route from the transmission flow through a hidden quantity into "
                    "the infectious balance",
                    ("stage",),
                ),
                Condition(
                    "It enters only after that stage.",
                    "exclusive",
                    "every effective path from the transmission flow into the "
                    "infectious balance passes through the proposed incubation "
                    "quantity. Follow the paths one by one, because holding all hidden "
                    "quantities would also block routes that have nothing to do with "
                    "incubation. Leave this open if it is unclear which quantity is "
                    "the stage",
                ),
                Condition(
                    "Transmission declines as susceptibles are depleted.",
                    "depletion",
                    "a hidden source runs down as transmission proceeds, and "
                    "transmission falls with it",
                    ("more", "fewer"),
                ),
            ),
            (
                Condition(
                    "Transmission is proportional to the susceptible and to the "
                    "infectious fraction.",
                    "mass action",
                    "one product of the contact level, the hidden source and the "
                    "infectious fraction",
                ),
            ),
            "Whether contacts multiply transmission, unless the equations settle it: "
            "the growing effect only shows that the response depends on the time of "
            "the change. Whether a bypass exists, unless the equations settle it: a "
            "small bypass leaves the response gradual, and a fast stage without one "
            "makes it look direct. The exposed and susceptible fractions as "
            "identities. Depletion versus another delayed negative feedback, such as a "
            "change in behaviour.",
        ),
    ),
    "chemotaxis": (
        Clause(
            0,
            (0,),
            (
                Condition(
                    "An internal state gradually compensates a sustained change of "
                    "attractant.",
                    "compensation",
                    "the route from attractant over a hidden quantity to activity, "
                    "directly or through the activity itself, opposes the direct "
                    "effect of attractant and is slower",
                ),
                Condition(
                    "Activity returns toward its pre-stimulus level.",
                    "return",
                    "a property of the response; no graph certifies it",
                    ("return",),
                ),
            ),
            (
                Condition(
                    "The compensation outlasts the attractant.",
                    "after-effect",
                    "the hidden quantity changes the activity also without attractant, "
                    "and not only as a factor of the effect of attractant",
                    ("rebound",),
                ),
                Condition(
                    "The return is complete.",
                    "complete return",
                    "a property of the response; no graph certifies it",
                    ("settling",),
                ),
                Condition(
                    "The activity itself drives the compensation.",
                    "feedback",
                    "the rate of the hidden quantity depends on the activity and not "
                    "on attractant alone",
                ),
            ),
            "Methylation as the identity. Whether the state responds to activity or to "
            "the attractant itself. An exact return: the text says toward.",
            "More attractant lowers activity at once. The other contrasts take this "
            "direction from the data.",
            ("drop",),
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
    own: np.ndarray | None = None  # change from the run's own level before the onset
    error: float = 0.0  # largest numerical error of the difference, in the same SDs


# A value and the knot where it occurs. A knot without a value means that the window
# ends too early to tell. Neither means that there is nothing to read.
Reading = tuple[float | None, int | None]
# Lowest and highest value that a reading can have within the numerical error of its
# curves, and whether it can also be without a value. None if it never has a value.
Spread = tuple[float, float, bool] | None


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


def _answers_early(p: Pair, o: Mapping, margin: float = 0.0) -> bool:
    """Is that response visible soon after the onset?

    A reading that stops here is the same for every run with the same history so far,
    whatever its input does later.
    """
    part = o["direction"] * p.difference[p.onset : p.onset + EARLY_KNOTS + 1]
    return bool(np.any(part + margin >= NEGLIGIBLE_SD))


def _late(p: Pair) -> float:
    """Largest difference that still occurs at the end of the run."""
    return farthest(p.difference[-LATE_KNOTS:])


def remainder(p: Pair, o: Mapping) -> Reading:
    """Largest difference over the last knots, while the input is still changed.

    Nothing has returned if there was no response, so a constant output has no value.
    """
    return (_late(p) if _answers(p, o) else None), None


def returned(p: Pair, o: Mapping) -> Reading:
    """Share of the largest response that stays undone at the end of a held input."""
    late = remainder(p, o)[0]
    return (None if late is None else 1.0 - late / extreme(p, o)[0]), None


def settled(p: Pair, o: Mapping) -> Reading:
    """Time from the change to the last entry into the recovery band.

    An entry near the end of the run may be a passage. It needs the same number of
    further knots inside the band as a recovery in :mod:`scoring`; otherwise the window
    cuts it off, and only the knot of the entry is returned.
    """
    if not _answers(p, o):
        return None, None
    knot = extreme(p, o)[1]
    outside = np.flatnonzero(np.abs(p.difference[knot:]) > RECOVERY_BAND_SD)
    k = knot + (int(outside[-1]) + 1 if len(outside) else 0)
    if k >= len(p.time):
        return None, None
    if k + RECOVERY_DWELL_KNOTS >= len(p.time):
        return None, k
    return float(p.time[k] - p.time[_from(p, o)]), None


def _quotient(low: tuple[float, float], high: tuple[float, float]) -> tuple:
    """Range of ``high / low`` for two positive numbers, each known within a range."""
    top = high[1] / low[0] if low[0] > 0 else np.inf
    return max(high[0], 0.0) / low[1], top


def _early(p: Pair, o: Mapping) -> tuple[list[tuple[float, float]], bool, bool]:
    """Ranges of the two early effects of a pair, and if they may or must be readable.

    Both effects need the stated sign and the response has to become visible soon.
    """
    part = o["direction"] * p.difference[p.onset : p.onset + 2]
    ranges = [(float(v) - p.error, float(v) + p.error) for v in part]
    may = min(r[1] for r in ranges) > 0 and _answers_early(p, o, p.error)
    must = min(r[0] for r in ranges) > 0 and _answers_early(p, o, -p.error)
    return ranges, may, must


def early_ratio(p: Pair, o: Mapping) -> Reading:
    """Second reading of the response over its first: how gradually it sets in.

    The input ramps over one interval and then stays. In the simplest cases a direct
    linear term gives a ratio of 3 and one slow hidden stage a ratio of 7. The ratio
    still does not tell whether a bypass exists. A stage with a small direct term beside
    it gives 6.1, a direct fourth-power response 6.0, and one fast stage alone 3.4.

    A ratio says nothing about sign or size, so both readings must have the stated sign,
    and the response must become visible soon.
    """
    first, second = p.difference[p.onset : p.onset + 2]
    signs = min(o["direction"] * first, o["direction"] * second)
    if signs <= 0 or not _answers_early(p, o):
        return None, None
    return float(second / first), None


def early_ratio_spread(p: Pair, o: Mapping) -> Spread:
    ranges, may, must = _early(p, o)
    return (*_quotient(*ranges), not must) if may else None


def early_ratio_finest(p: Pair) -> float:
    return float(np.abs(p.difference[p.onset : p.onset + 2]).min())


def first_change(p: Pair, o: Mapping) -> Reading:
    """Relative change of a displaced start over the first interval.

    The displacement has to be gone at the end; an output that never moves has no
    value.
    """
    gone = abs(_late(p)) < NEGLIGIBLE_SD
    return (float(p.difference[1] / p.difference[0] - 1.0) if gone else None), None


def first_change_spread(p: Pair, o: Mapping) -> Spread:
    """The start itself is exact, so only the second reading has an error."""
    late, first = abs(_late(p)), p.difference[0]
    if late - p.error >= NEGLIGIBLE_SD:
        return None
    ends = [(p.difference[1] + e) / first - 1.0 for e in (-p.error, p.error)]
    return float(min(ends)), float(max(ends)), late + p.error >= NEGLIGIBLE_SD


def first_change_finest(p: Pair) -> float:
    return float(abs(p.difference[1] - p.difference[0]))


def effect_growth(p: Pair, o: Mapping) -> Reading:
    """Growth of the early effect per unit input from one onset to a later one.

    Both effects need the stated sign, and both responses must become visible. In a
    linear time-invariant system the effect does not grow. Growth therefore shows that
    the effect depends on the time of the change. It does not show why: an input that
    only adds to a rate gives growth as well if the background slows the decay.
    """
    pairs = (p, p.later)
    early, late = (q.difference[q.onset + 1] / q.change for q in pairs)
    signs = min(o["direction"] * early, o["direction"] * late)
    if signs <= 0 or not all(_answers_early(q, o) for q in pairs):
        return None, None
    return float(late / early - 1.0), None


def effect_growth_spread(p: Pair, o: Mapping) -> Spread:
    effects, readable, certain = [], True, True
    for q in (p, p.later):
        value, error = o["direction"] * q.difference[q.onset + 1] / q.change, q.error
        low, high = (value + e / abs(q.change) for e in (-error, error))
        readable &= bool(high > 0 and _answers_early(q, o, error))
        certain &= bool(low > 0 and _answers_early(q, o, -error))
        effects.append((float(low), float(high)))
    if not readable:
        return None
    low, high = _quotient(*effects)
    return low - 1.0, high - 1.0, not certain


def effect_growth_finest(p: Pair) -> float:
    return float(min(abs(q.difference[q.onset + 1]) for q in (p, p.later)))


@dataclass(frozen=True)
class Measure:
    """How a reading is taken, in which unit, and when a model agrees with it."""

    read: Callable[[Pair, Mapping], Reading]
    unit: str  # SD | share | ratio | time
    rule: str  # factor: sign and size; share; within: at most the limit; between
    limit: float
    upper: float = np.inf  # only for the rule "between"
    window: int | None = None  # knots after the onset that are read; None: all
    # Only for readings of the first few knots. Their differences are far below 0.05 SD,
    # so the numerical error of a forecast, or any noise, can decide them.
    spread: Callable[[Pair, Mapping], Spread] | None = None
    finest: Callable[[Pair], float] | None = None  # smallest difference that is read


MEASURES = {
    "extreme": Measure(extreme, "SD", "factor", NEGLIGIBLE_SD),
    "reversal": Measure(reversal, "SD", "factor", NEGLIGIBLE_SD),
    "remainder": Measure(remainder, "SD", "within", NEGLIGIBLE_SD),
    "returned": Measure(returned, "share", "share", 0.1),
    "settled": Measure(settled, "time", "factor", 0.0),
    "early_ratio": Measure(
        early_ratio,
        "ratio",
        "between",
        5.0,
        9.0,
        window=EARLY_KNOTS,
        spread=early_ratio_spread,
        finest=early_ratio_finest,
    ),
    "first_change": Measure(
        first_change,
        "share",
        "within",
        0.02,
        spread=first_change_spread,
        finest=first_change_finest,
    ),
    "effect_growth": Measure(
        effect_growth,
        "share",
        "factor",
        0.1,
        window=EARLY_KNOTS,
        spread=effect_growth_spread,
        finest=effect_growth_finest,
    ),
}


def _pair(
    system: System,
    curves: Callable,
    c: Contrast,
    event: str,
    sd: Mapping,
    accuracy: Callable[[str], float],
) -> Pair | None:
    """One comparison, or None if either run has no valid curve."""
    lookup: dict[str, Event] = {e.event_id: e for e in training(system)}
    first, second = (lookup[f"train_{n}"] for n in (event, c.control))
    a, b = (curves(e.event_id, c.output) for e in (first, second))
    if a is None or b is None:
        return None
    if not sd[c.output] > 0:
        raise ValueError(f"{c.output} does not vary in the fitting events")
    ranges = segments(system, first, second)
    onset, end = (ranges[0][0], ranges[-1][1]) if ranges else (0, 0)
    change = (event_knots(system, first) - event_knots(system, second))[:, onset]
    size = float(change[np.argmax(change != 0)])
    return Pair(
        (a - b) / sd[c.output],
        clock(system),
        onset,
        end,
        size,
        own=(a - a[max(onset - 1, 0)]) / sd[c.output],
        error=sum(accuracy(e.event_id) for e in (first, second)),
    )


def _read(pair: Pair | None, c: Contrast) -> dict:
    """Value, time since the change and whether the window cuts the reading off."""
    if pair is None:
        return {"value": None, "cut_off": False, "time_since_change": None}
    value, knot = MEASURES[c.measure].read(pair, c.options)
    since = None
    if knot is not None:
        since = float(pair.time[knot] - pair.time[_from(pair, c.options)])
    return {
        "value": value,
        "cut_off": value is None and knot is not None,
        "time_since_change": since,
    }


def readings(
    system: System,
    curves: Callable,
    sd: Mapping[str, float],
    contrasts: Sequence[Contrast] | None = None,
    accuracy: float | Callable[[str], float] = ACCURACY_SD,
) -> list[dict]:
    """Read every contrast of one system from any set of training curves.

    ``curves(event_id, output)`` returns an array under design names, or None for a run
    without a valid forecast. The same function therefore serves the clean data and a
    model's replay of the 16 training runs; for a replay use :func:`replayed`, which
    checks it first. ``contrasts`` replaces the named ones, for example by those that
    one fitting half can read (see :mod:`folds`).

    ``accuracy`` is the largest numerical error of a curve in training SD, for all
    events or by event. It matters only for the readings of the first few knots. For
    these ``tolerated_error`` says up to which error of a difference the very same
    curves would still agree with themselves.
    """
    out, bound = [], accuracy if callable(accuracy) else lambda event: accuracy
    for c in CONTRASTS[system.key] if contrasts is None else contrasts:
        measure = MEASURES[c.measure]
        pair = _pair(system, curves, c, c.event, sd, bound)
        if "later" in c.options:
            later = _pair(system, curves, c, c.options["later"], sd, bound)
            pair = replace(pair, later=later) if pair and later else None
        spread, own = None, None
        if pair and measure.spread:
            spread = measure.spread(pair, c.options)
        if pair and c.old_level:
            own = replace(pair, difference=pair.own)
        old = _read(own, c)
        out.append(
            {
                "system": system.key,
                "contrast": c.key,
                "available": pair is not None,
                **_read(pair, c),
                "unit": measure.unit,
                "lowest": spread[0] if spread else None,
                "highest": spread[1] if spread else None,
                "may_have_no_value": spread[2] if spread else bool(measure.spread),
                "finest_difference": measure.finest(pair)
                if pair and measure.finest
                else None,
                "assumed_error": max(q.error for q in (pair, pair.later) if q)
                if pair
                else None,
                "tolerated_error": _tolerance(measure, pair, c.options)
                if pair
                else None,
                "own_value": old["value"],
                "own_cut_off": old["cut_off"],
                "own_time_since_change": old["time_since_change"],
            }
        )
    return out


def replayed(
    system: System,
    submission: Submission,
    names: Mapping[str, str],
    sd: Mapping[str, float],
    contrasts: Sequence[Contrast] | None = None,
    accuracy: float | Callable[[str], float] = ACCURACY_SD,
) -> list[dict]:
    """Readings of a model's replay. Only its own valid curves count.

    ``names`` gives the submitted name of every training event, by design name. A curve
    that breaks its start or its value constraint has numbers and is no evidence. Nor
    is a fallback, because it does not come from the model.
    """
    if not isinstance(submission, Submission):
        raise TypeError("check the replay before reading it")

    def curves(event: str, output: str) -> np.ndarray | None:
        replaced = submission.events[names[event]].fallback
        return None if replaced else submission.curve(names[event], output)

    return readings(system, curves, sd, contrasts, accuracy)


def _with_error(p: Pair, error: float) -> Pair:
    """The same pair with one numerical error for all its differences."""
    later = replace(p.later, error=error) if p.later else None
    return replace(p, error=error, later=later)


def _tolerance(m: Measure, p: Pair, o: Mapping) -> float | None:
    """The largest numerical error with which these very curves agree with themselves.

    Only for the early readings. Beyond it a right size cannot be told from a wrong one.
    """
    value, _ = m.read(p, o)
    if m.spread is None or value is None:
        return None

    def told(error: float) -> bool:
        low, high, lost = m.spread(_with_error(p, error), o) or (None, None, True)
        row = {"lowest": low, "highest": high, "may_have_no_value": lost}
        return low is not None and not _undecided(m, row, value)

    good, bad = 1e-12, 1.0
    if not told(good):
        return 0.0
    for _ in range(60):  # the range only grows with the error
        middle = float(np.sqrt(good * bad))
        good, bad = (middle, bad) if told(middle) else (good, middle)
    return good


# ----------------------------------------------------------------- truth and replay
def informative(contrast: Contrast, reading: Mapping) -> bool:
    """Does the true system itself show what the contrast asks?"""
    m, value = MEASURES[contrast.measure], reading["value"]
    if value is None:
        return False
    if m.rule == "within":
        return abs(value) <= m.limit
    if m.rule == "between":
        return m.limit < value < m.upper
    wanted = contrast.options.get("direction") if m.unit == "SD" else 1
    return abs(value) > m.limit and (wanted is None or np.sign(value) == wanted)


def _size(m: Measure, value: float | None, truth: float) -> str:
    """Outcome of one value against the true one."""
    if value is None:
        return "miss"
    if m.rule == "within":
        return "match" if abs(value) <= m.limit else "miss"
    if m.rule == "between":  # too much of the effect is another size, not its absence
        inside = "match" if value < m.upper else "sign_only"
        return inside if value > m.limit else "miss"
    if m.rule == "factor" and RATIO[0] <= value / truth <= RATIO[1]:
        return "match"  # also where half of a true effect lies below the limit
    return size_outcome(value, truth, m.limit, m.rule == "share")


def _undecided(m: Measure, row: Mapping, truth: float) -> bool:
    """Can the numerical error of the curves change the outcome of this reading?

    Outcomes only change at the limits of the rule, so it is enough to look at both ends
    of the possible range, at the limits inside it and between them.
    """
    if row["lowest"] is None:
        return False
    limits = [m.limit, m.upper] if m.rule == "between" else [-m.limit, m.limit]
    if m.rule == "factor":
        limits += [0.0, *(truth * r for r in (*RATIO, *CLOSE))]
    limits = [v for v in limits if np.isfinite(v)]
    beyond = 2 * max(map(abs, limits)) + 1  # any value past the last limit will do
    low, high = row["lowest"], min(row["highest"], max(beyond, row["lowest"]))
    points = sorted({low, high, *(v for v in limits if low < v < high)})
    points += [(a + b) / 2 for a, b in pairwise(points)]
    found = {_size(m, v, truth) for v in points}
    if row["may_have_no_value"]:
        found.add("miss")
    return len(found) > 1


def _judged(
    m: Measure, truth: Mapping, replay: Mapping, knot: float, own: str = ""
) -> tuple[str, str | None]:
    """Outcome of the size and of the time of one reading."""
    r, p = truth[f"{own}value"], replay[f"{own}value"]
    if replay[f"{own}cut_off"]:
        # The true time is not earlier than the entry that was seen. That can be enough.
        least = replay[f"{own}time_since_change"]
        late = m.unit == "time" and least > max(RATIO[1] * r, r + TIME_KNOTS * knot)
        return ("sign_only" if late else "censored"), None
    if not own and _undecided(m, replay, r):
        return "undecided", None
    size, timing = _size(m, p, r), None
    most = np.inf if own else truth["tolerated_error"]
    if size == "match" and most is not None and replay["assumed_error"] > most:
        # Where even the exact curves would be undecided, only a response of a wrong
        # size can give a decided ratio. That must not count as agreement.
        return "undecided", None
    s, t = (x[f"{own}time_since_change"] for x in (truth, replay))
    if s is not None and size in ("match", "sign_only"):
        near = abs(t - s) <= TIME_KNOTS * knot * (1 + 1e-9)
        alike = s > 0 and RATIO[0] <= t / s <= RATIO[1]
        timing = "match" if near or alike else "miss"
    return size, timing


def compare(
    system: System,
    truth: list[dict],
    replay: list[dict],
    contrasts: Sequence[Contrast] | None = None,
) -> list[dict]:
    """Set a replay beside the truth. Its reading and its timing are judged apart.

    A contrast about an old level is judged twice: on the difference to the control, as
    all contrasts, and on the change from the run's own level (``own_`` fields).
    """
    knot = float(clock(system)[1])
    out = []
    named = CONTRASTS[system.key] if contrasts is None else contrasts
    pairs = zip(named, truth, replay, strict=True)
    for c, a, b in pairs:
        expected = (system.key, c.key)
        if any((r["system"], r["contrast"]) != expected for r in (a, b)):
            raise ValueError(f"the readings are not those of {system.key} {c.key}")
        found = {}
        for own in ("", "own_") if c.old_level else ("",):
            if not informative(c, {"value": a[f"{own}value"]}):
                found[own] = "not_scored", None
            elif not b["available"]:
                found[own] = "failure", None
            else:
                found[own] = _judged(MEASURES[c.measure], a, b, knot, own)
        size, timing = found[""]
        own_size, own_timing = found.get("own_", (None, None))
        out.append(
            {
                "system": system.key,
                "contrast": c.key,
                "truth": a["value"],
                "replay": b["value"],
                "unit": MEASURES[c.measure].unit,
                "truth_time": a["time_since_change"],
                "replay_time": b["time_since_change"],
                "size": size,
                "timing": timing,
                "replay_lowest": b["lowest"],
                "replay_highest": b["highest"],
                "own_truth": a["own_value"],
                "own_replay": b["own_value"],
                "own_truth_time": a["own_time_since_change"],
                "own_replay_time": b["own_time_since_change"],
                "own_size": own_size,
                "own_timing": own_timing,
            }
        )
    return out


JUDGED = ("present", "absent", "unclear")  # results of a check on the equations
BEHAVIOUR = {  # what one contrast says about a replay, by the outcome of its reading
    "match": "agrees",
    "sign_only": "differs",  # right direction, but a size or a time is clearly off
    "miss": "fails",  # the effect is absent, reversed or outside its limit
    "undecided": "indeterminate",  # the numerical error of the curves decides it
    "failure": "unavailable",  # no valid replay, hence no evidence either way
    "censored": "cut off",  # the run ends too early to tell
    "not_scored": "not testable",  # the data themselves do not show it
}
OWN_LEVEL = ", own level"  # after the name of a contrast that is read a second time


def behaviour(row: Mapping) -> str:
    """Label of one compared contrast."""
    label = BEHAVIOUR[row["size"]]
    return "differs" if label == "agrees" and row["timing"] == "miss" else label


def own_level(row: Mapping) -> str:
    """Label of the same reading from the run's own level, or nothing.

    Only a contrast about an old level has one. A drifting control can make the
    difference return although the output itself does not, or the reverse.
    """
    if row["own_size"] is None:
        return ""
    return behaviour({"size": row["own_size"], "timing": row["own_timing"]})


def _labels(row: Mapping) -> dict[str, str]:
    own = own_level(row)
    return {row["contrast"]: behaviour(row)} | (
        {row["contrast"] + OWN_LEVEL: own} if own else {}
    )


def evidence(
    system: System, compared: list[dict], equations: Mapping[int, str] | None = None
) -> list[dict]:
    """Equations, behaviour and open points of every condition, side by side.

    The rows of a sentence hold its stated conditions first and then the stronger
    readings, marked in ``standing``. ``equations`` holds the results of an equation
    check that was made elsewhere, by position in the returned list: present, absent or
    unclear. The behaviour lists each contrast on its own, so the two eyes and the two
    directions of A7 stay apart. A contrast that was not compared, for example because a
    fitting half cannot read it, is "not read". No field is derived from another, and
    there is no common verdict.
    """
    found, equations = {r["contrast"]: r for r in compared}, equations or {}
    out: list[dict] = []
    for c in CLAUSES[system.key]:
        for standing, group in (("stated", c.conditions), ("stronger", c.stronger)):
            for x in group:
                labels: dict[str, str] = {}
                for k in x.contrasts:
                    labels |= _labels(found[k]) if k in found else {k: "not read"}
                out.append(
                    {
                        "system": system.key,
                        "sentence": c.sentence,
                        "standing": standing,
                        "kind": x.kind,
                        "says": x.says,
                        "look_for": x.equations,
                        "equations": equations.get(len(out), "not checked"),
                        "behaviour": labels,
                        "unresolved": c.unresolved,
                    }
                )
    if set(equations) - set(range(len(out))):
        raise ValueError("an equation result refers to no condition")
    if set(equations.values()) - set(JUDGED):
        raise ValueError(f"an equation result is one of {JUDGED}")
    if any(r["system"] != system.key for r in compared):
        raise ValueError("the contrasts belong to another system")
    return out


def tally(compared: Iterable[Mapping], stated: Iterable[Mapping]) -> dict:
    """Behaviour checks, once per contrast and once per associated condition.

    ``checks`` counts the differences to the control, one per contrast. ``own_level``
    counts the second reading of the contrasts about an old level. A condition with
    several contrasts counts once, apart for what the text states and for stronger
    readings. A condition without any evidence is counted as such, since zero failures
    mean little where nothing could be read.
    """
    compared, stated = list(compared), list(stated)
    labels = dict.fromkeys(BEHAVIOUR.values(), 0)
    judged = {"agrees", "differs", "fails"}
    out = {
        "checks": labels | Counter(behaviour(r) for r in compared),
        "own_level": labels | Counter(own_level(r) for r in compared if own_level(r)),
    }
    for standing, name in (("stated", "conditions"), ("stronger", "stronger_readings")):
        rows = [
            set(r["behaviour"].values())
            for r in stated
            if r["standing"] == standing and r["behaviour"]
        ]
        out[f"{name}_with_a_check"] = len(rows)
        out[f"{name}_with_a_failed_check"] = sum("fails" in x for x in rows)
        out[f"{name}_without_evidence"] = sum(not x & judged for x in rows)
    return out


# ------------------------------------------------------------------------ the table
def predicate(system: System, clause: Clause) -> list[str]:
    """The formal requirements that the frozen interface receives for one clause."""
    rows = [system.requirements[i] for i in clause.requirements]
    return [f"{kind}({source} → {target})" for kind, source, target in rows]


def audit(system: System) -> dict:
    """Design record of the clauses, with the search's own extra assumptions.

    The contrasts are behaviour checks that belong to a condition. They do not decide
    whether a model contains the mechanism.
    """
    task = Task.model_validate(formal_reading(system, "named", "hard"))
    contract = formal_contract.construction(task)
    return {
        "clauses": [
            {
                "text": system.clause_named[c.sentence],
                "formal_predicate": predicate(system, c),
                **{
                    name: [
                        {
                            "says": x.says,
                            "kind": x.kind,
                            "check_in_equations": x.equations,
                            "training_contrasts": list(x.contrasts),
                        }
                        for x in group
                    ]
                    for name, group in (
                        ("conditions_stated_by_the_text", c.conditions),
                        ("stronger_readings_without_obligation", c.stronger),
                    )
                },
                "must_stay_unresolved": c.unresolved,
                "shown_by_training_but_not_stated": c.beyond,
            }
            for c in CLAUSES[system.key]
        ],
        "extra_search_assumptions": list(dict.fromkeys(contract["assumptions"])),
        "requirements_same_in_every_tier_and_rendering": True,
    }
