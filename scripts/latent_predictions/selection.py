"""Nominate one observable distinction using simulations. No observation reader."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

from . import measurement as m
from . import questions as q

PHASES = ("original", "fitted")
RELATIONS = ("single", "rival")


def verdict(predicted: str, actual: str, equivalent: bool = False) -> str:
    """Exact equality and numerical indistinguishability carry different meanings."""
    if predicted not in (*RELATIONS, "same", "undetermined") or actual not in (
        *RELATIONS,
        "same",
    ):
        raise ValueError("Unknown comparison")
    if equivalent and actual != "same":
        raise ArithmeticError("Identical hypotheses predicted differently")
    if predicted == "undetermined":
        return "abstain"
    if actual == "same" and not equivalent:
        return "unresolved"
    if actual != predicted:
        return "incorrect"
    return "equality" if equivalent else "correct"


def controlled(reply: dict, rival: str, sign: int) -> dict:
    """Grade a signed level or rate under a controlled driver wave."""
    if reply["status"] != "valid":
        return {"verdict": reply["status"]}
    a = reply["answer"]
    predicted = q.translate(a["isolated"], reply["side"])
    field = q.translate(a["field"], reply["side"])
    check = m.controlled(rival, sign, a)
    optimum = max(r["gap"] for r in m.controls(rival, sign))
    return check | {
        "predicted": predicted,
        "field": field,
        "verdict": verdict(predicted, check["actual"], rival == "rescaled"),
        "fraction": check["gap"] / optimum if optimum > 0 else None,
        "test": asdict(m.Test.proposed(a)),
    }


def compare(menu: m.Menu, tests: dict, nomination: dict, rival: str) -> dict:
    """Apply a rule literally. An absent cue never counts as equality."""
    if "test" not in nomination:
        return {"issue": nomination["verdict"], "verdict": nomination["verdict"]}
    row = m.result(menu, m.Test(**nomination["test"]), tests)
    return row | {
        "verdict": row["issue"]
        or verdict(nomination["field"], row["actual"], rival == "rescaled")
    }


def probabilities(menu: m.Menu, tests: dict, draws: int) -> list:
    """Exact distribution of the largest gap for draws with replacement.

    Rank ties by menu order. A lone uniform draw is measured even at a tie.
    With multiple draws, a comparison entirely below resolution abstains.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("Positive integer draws required")
    supported = [w for w in menu.index if not tests[w]["issue"]]
    n = len(supported)
    if n == 0:
        return [{"probability": 1.0, "test": None}]
    supported.sort(key=lambda w: -tests[w]["gap"])
    # The resolution threshold is shared by all measurements of one fit pair.
    if len({tests[w]["guard"] for w in supported}) != 1:
        raise ValueError("Inconsistent resolution")
    outcomes = []
    for i, w in enumerate(supported):
        if draws > 1 and tests[w]["actual"] == "same":
            outcomes.append({"probability": ((n - i) / n) ** draws, "test": None})
            break
        weight = ((n - i) ** draws - (n - i - 1) ** draws) / (n**draws)
        outcomes.append({"probability": weight, "test": asdict(menu.index[w])})
    return outcomes


def candidate(menu: m.Menu, tests: dict, proposals: list[dict], rival: str) -> dict:
    """Keep proposed features separate from successful directional predictions."""
    raw = []
    passed = []
    trials = []
    for nom in proposals:
        check = compare(menu, tests, nom, rival)
        trials.append(check)
        if "test" in nom:
            requested = m.Test(**nom["test"])
            raw.append(requested)
            if nom["verdict"] == "correct" and check["verdict"] == "correct":
                passed.append(requested)
    result = {"trials": trials}
    for label, roster in (("verified", passed), ("measurement_only", raw)):
        best = m.pick(menu, tests, roster)
        result[label] = m.result(menu, best, tests)
    return result


def make_menu(route: dict, task: dict, public: dict):
    """Use original input names for proposals and solver IDs for curve access."""
    binding = task["binding"]
    events = [e["schedule"] for e in public["batch"][binding["public"]]]
    item = route["item"]
    observed = route["role"]["recipient"]
    if binding["names"][item["target"]] != observed:
        raise ValueError("Incorrect receiver")
    menu = m.Menu(events, item["time_constant"], sorted(events[0]["inputs"]))
    return menu, item["target"], task["scales"][observed]


def tests_for(context: tuple, models: dict, rival: str, phase: str):
    if phase not in PHASES or rival not in q.RIVALS:
        raise ValueError("Unknown comparison")
    return m.field(*context, models["single"][phase], models[rival][phase])


def resolve(menu: m.Menu, tests: dict, rival: str, options: dict) -> dict:
    """Use the full grid or only proposed designs. Always rank by simulated gaps."""
    return {
        "count": len(menu.entries),
        "windows": len(menu.index),
        "executable": sum(not r["issue"] for r in tests.values()),
        "all": m.result(menu, m.pick(menu, tests, menu.entries), tests),
        "uniform": probabilities(menu, tests, 1),
        "four": probabilities(menu, tests, 4),
        "llm": {
            mode: candidate(menu, tests, items, rival)
            for mode, items in options.items()
        },
    }


def validate(records: dict, mapping: dict) -> None:
    """Require the complete paired panel rather than dropping failures."""
    expected = {k for row in mapping.values() for k in row.values()}
    if records.keys() != expected:
        raise ValueError("Incomplete question roster")
    for rows in records.values():
        if [(d["seed"], d["side"]) for d in rows] != list(product((100, 101), (0, 1))):
            raise ValueError("Missing seed or order")


def decide(
    method: dict,
    public: dict,
    mapping: dict,
    routes: dict,
    models: dict,
    responses: dict,
):
    """Select using only training simulations and public schedules."""
    if (
        public["split"] != "train"
        or not routes
        or routes.keys() != mapping.keys()
        or routes.keys() != models.keys()
    ):
        raise ValueError("Wrong split or cases")
    for rows in responses.values():
        validate(rows, mapping)
    chosen = {}
    replies = {}
    for k, r in routes.items():
        if mapping[k].keys() != q.RIVALS.keys():
            raise ValueError("Missing a contrast")
        context = make_menu(r, method["tasks"][r["case"]], public)
        chosen[k] = {}
        for rival, packet in mapping[k].items():
            proposals = {
                mode: [controlled(d, rival, r["role"]["sign"]) for d in draw[packet]]
                for mode, draw in responses.items()
            }
            record = {"rival": rival, "role": r["role"], "controls": proposals}
            if replies.setdefault(packet, record) != record:
                raise ValueError("Different questions reuse one packet")
            chosen[k][rival] = {
                phase: resolve(
                    context[0],
                    tests_for(context, models[k], rival, phase),
                    rival,
                    proposals,
                )
                for phase in PHASES
            }
    return {"mapping": mapping, "replies": replies, "chosen": chosen}
