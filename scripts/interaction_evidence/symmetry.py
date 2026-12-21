"""Retrospective sign checks for two-argument simulations, after fitting only."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from scripts.curve_families import grammar, search, subsets

AXES = ("X", "Y", "both")
TOL = 1e-10


@lru_cache(maxsize=512)
def behavior(formula: str, scale: int, order: tuple[str, ...]) -> tuple[str, ...]:
    """Test centered rate reflections. Reject one-variable and additive effects."""
    if sorted(order) != ["a", "b"]:
        return ()
    expression = grammar.bind(grammar.compile_shape(formula), scale, *order)
    fn = subsets._rates(("a", "b"), (expression,))
    x, y = np.random.default_rng(120621).uniform(-1, 1, (2, 192))
    zero = np.zeros_like(x)
    data = np.concatenate(
        [
            np.array(z)
            for z in ((x, y), (-x, y), (x, -y), (-x, -y), (x, zero), (zero, y))
        ],
        axis=1,
    )
    values = np.asarray(fn(data))[-1].reshape(6, -1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite simulation response")
    original = values[0]
    norm = np.linalg.norm(original)
    if norm < 1e-13 or np.linalg.norm(original - values[4] - values[5]) <= TOL * norm:
        return ()
    result = []
    for reflected in values[1:4]:
        if np.linalg.norm(original - reflected) <= TOL * norm:
            result.append("even")
        elif np.linalg.norm(original + reflected) <= TOL * norm:
            result.append("odd")
        else:
            result.append("neither")
    return tuple(result)


def preference(clue: dict) -> dict:
    """Compare two restricted scores without assuming either restriction holds."""
    result = {}
    for event, scores in clue.get("reversal", {}).items():
        for label, other in (("even", "odd"), ("odd", "even")):
            if scores[label] > max(0, scores[other]):
                result[event] = label
    return result


def indicators(truth: str, clue: dict) -> tuple[dict, dict]:
    """Mark the true centered symmetries and those supported by training scores."""
    actual = behavior(truth, 3, ("a", "b"))
    if not actual:
        raise ValueError("Expected a true interaction")
    rules = {}
    best = preference(clue)
    for key, label in zip(AXES, actual, strict=True):
        if label == "neither":
            continue
        rules[key] = label
    return rules, {k: v for k, v in rules.items() if best.get(k) == v}


def admits(forms: list[str], rules: dict) -> bool:
    """Require one interaction to satisfy all indicated signs simultaneously."""
    if not rules:
        raise ValueError("No indicated sign")
    slots = {s: {"text": s} for s in ("a", "b")}
    for term in search.menu(slots, tuple(forms)).values():
        checks = behavior(term["family"], term["scale"], tuple(term["arguments"]))
        if checks and all(checks[AXES.index(k)] == v for k, v in rules.items()):
            return True
    return False


def evaluate(cases: dict, arguments: tuple[str, str]) -> list[dict]:
    """Ground truth is read from scored simulation records, never given to search."""
    rows = []
    for key, trial in sorted(cases.items()):
        if (
            "reversal" in trial["clue"]
            and tuple(trial["clue"].get("pair", ())) != arguments
        ):
            raise ValueError("Inconsistent order of simulator coordinates")
        rules, hints = indicators(trial["truth"], trial["clue"])
        matches = {
            arm: admits(reply["forms"], hints) if hints else None
            for arm, reply in trial["answers"].items()
        }
        rows.append(
            {
                "key": key,
                "truth": trial["truth"],
                "true_signs": rules,
                "preferred": preference(trial["clue"]),
                "indicated": hints,
                "matches": matches,
            }
        )
    return rows
