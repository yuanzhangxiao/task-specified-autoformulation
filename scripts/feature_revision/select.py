"""Replay bounded policies on the same independent attempts, never stacking edits."""

from __future__ import annotations

from dataclasses import dataclass

from scripts.coupled_revision import trial

from . import fit


@dataclass(frozen=True)
class Rule:
    """A policy is specified before seeing any fitted checkpoint."""

    breadth: int | None = 3
    repeat: int = 2
    edit_support: int = 2
    refit_only: bool = False
    objective: str = "shape"
    partial: bool = False
    no_increase: bool = False


PRIMARY = "bounded"
POLICIES = {
    "first": Rule(breadth=1),
    "refit": Rule(refit_only=True),
    PRIMARY: Rule(),
    "ordinary": Rule(objective="ordinary"),
    "strict_loss": Rule(no_increase=True),
    "repeated": Rule(breadth=None),
    "single_edit": Rule(breadth=None, edit_support=1),
    "any": Rule(breadth=None, edit_support=1, repeat=1),
    "partial": Rule(breadth=None, edit_support=1, repeat=1, partial=True),
}


def batches(groups: list[dict], rule: Rule):
    """The second batch runs only after failure of the first batch."""
    tasks = [(i, g) for i, g in enumerate(groups) if g["misses"] >= rule.repeat]
    tasks = tasks[: rule.breadth]
    yield [(i, "refit", rule.objective) for i, _ in tasks]
    if not rule.refit_only:
        yield [
            (i, mode, rule.objective)
            for i, g in tasks
            for mode in fit.MODES[1:]
            if mode in g
        ]


def tag(i: int, mode: str, objective: str) -> str:
    return f"{objective}-{i:03d}-{mode}"


def passes(check: dict, mode: str, rule: Rule, nmse: float) -> bool:
    if check["violations"] or (rule.no_increase and check["nmse"] > nmse):
        return False
    gains = check["gains"]
    if rule.partial:
        return gains["partial"] >= 1
    return gains["focal"] >= (1 if mode == "refit" else rule.edit_support)


def preference(check: dict) -> tuple:
    """Prefer more complete repairs before simplicity and numerical tie breaks."""
    gains = check["gains"]
    return (
        -gains["focal"],
        -gains["complete"],
        check["cost"],
        check["nmse"],
        check["rule"]["choice"],
    )


def decide(groups, get_slot, nmse: float, policy: str = PRIMARY) -> dict:
    """Evaluate only requested attempts. A shared cache can serve other policies."""
    rule = POLICIES[policy]
    tags = []
    work = dict.fromkeys(("calls", "extra", "integrations", "audits"), 0)
    choices = []
    for batch in batches(groups, rule):
        for i, mode, objective in batch:
            slot = get_slot(i, mode, objective)
            key = tag(i, mode, objective)
            if (
                slot["tag"] != key
                or slot["mode"] != mode
                or slot["objective"] != objective
                or type(slot["calls"]) is not int
                or not 0 <= slot["calls"] <= trial.LIMIT
                or len(slot["audits"]) > 3
                or key in tags
            ):
                raise ValueError("Mismatched attempt or budget")
            tags.append(key)
            for k in work:
                work[k] += len(slot[k]) if k == "audits" else slot[k]
            for a in slot["audits"]:
                if passes(a, mode, rule, nmse):
                    choices.append((i, mode, a))
        if choices:
            break
    record = {"work": work, "slots": tags, "selected": None}
    if choices:
        i, mode, best = min(choices, key=lambda c: preference(c[-1]))
        record["selected"] = {"index": i, "mode": mode, **best}
    return record
