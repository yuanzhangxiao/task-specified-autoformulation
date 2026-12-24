"""Distinguish compatibility, measurable separation and agreement with data."""

from __future__ import annotations

import itertools
from dataclasses import asdict

from scripts.latent_predictions import measurement as m
from scripts.latent_predictions import robust, signatures

from . import catalog
from . import certificate as cert


def classify(pair: dict, predictions: dict) -> dict:
    """A plausible name is never a pass. Both sides face the same library."""
    sets = {}
    for side in "AB":
        if side in pair:
            cert.pattern(pair[side])
        sets[side] = sorted(
            k
            for k, pr in predictions.items()
            if side in pair and cert.matches(pair[side], pr)
        )
    if set(pair) != {"A", "B"}:
        return sets | {"status": "incomplete"}
    if not all(sets.values()):
        return sets | {"status": "outside"}
    if set(sets["A"]) & set(sets["B"]):
        return sets | {"status": "overlap"}
    a, b = ("+".join(sets[s]) for s in "AB")
    return sets | {
        "status": "distinct",
        "tag": "|".join(sorted((a, b))),
        "reverse": a > b,
    }


def parse(tag: str) -> tuple[list[str], list[str]]:
    a, b = tag.split("|")
    first, second = a.split("+"), b.split("+")
    if (
        a >= b
        or not a
        or not b
        or "" in first + second
        or set(first) & set(second)
        or first != sorted(set(first))
        or second != sorted(set(second))
    ):
        raise ValueError("Invalid disjoint comparison")
    return first, second


def all_original():
    """All unordered nonempty disjoint subsets of the four incumbent families."""
    names = sorted(signatures.OPERATORS)
    for labels in itertools.product(range(3), repeat=len(names)):
        a, b = (
            "+".join(k for k, z in zip(names, labels, strict=True) if z == i)
            for i in (1, 2)
        )
        if a and b and a < b:
            yield a + "|" + b


def compare(first: dict, second: dict) -> bool:
    return any(
        a != b and "unknown" not in (a, b)
        for a, b in zip(cert.pattern(first), cert.pattern(second), strict=True)
    )


def originals(db: dict, role: str | None = None):
    """Include both initial statements unchanged, including an incompatible one."""
    by_pair = {}
    for s in db["slots"]:
        if role is None or s["role"] == role:
            key = (s["role"], s["mode"], s["seed"])
            side = s["side"]
            if side in by_pair.setdefault(key, {}):
                raise ValueError("Repeated side")
            by_pair[key][side] = s["claim"]
    for (r, mode, seed), pair in by_pair.items():
        if pair.keys() != {"A", "B"}:
            raise ValueError("Incomplete original pair")
        yield {"role": r, "mode": mode, "seed": seed, "pair": pair}


def coverage(db: dict, role: str | None = None, samples: list | None = None):
    """Reconsider every member against exactly the same mathematical options."""
    selected = list(originals(db, role)) if samples is None else samples
    preds = {
        k: cert.prediction(cert.compile_family(s)) for k, s in db["library"].items()
    }
    out = {}
    for arm in next(iter(db["roles"].values())):
        kinds = catalog.choices(db, arm, role)
        allowed = {k: preds[k] for k in kinds}
        out[arm] = [
            {k: v for k, v in row.items() if k in ("role", "mode", "seed", "arm")}
            | classify(row["pair"], allowed)
            for row in selected
        ]
    return out


def choose(metrics: dict, names: list[str]) -> str | None:
    """Prefer an incumbent in numerical ties on all-event training loss."""
    allowed = {
        k: metrics[k]["nmse"]
        for k in names
        if metrics[k]["nmse"] is not None and not metrics[k]["warnings"]
    }
    if not allowed:
        return None
    best = min(allowed.values())
    return min(
        (k for k, v in allowed.items() if v <= best + 1e-12),
        key=lambda k: (k not in signatures.OPERATORS, k),
    )


def features(context: tuple, models: dict) -> dict:
    menu, name, _ = context
    results = {}
    for k, entry in models.items():
        fitted = entry["fitted"]
        if not fitted["warnings"] and fitted["curves"]:
            results[k] = {
                "values": [
                    menu.value(win, fitted["curves"][win.event_index][name])
                    for win in menu.index
                ],
                "gap": fitted["gap"],
            }
    return results


def test_choice(context: tuple, values: dict, tag: str) -> dict:
    """Use forecast separation on training schedules before checking the window."""
    a, b = parse(tag)
    if not set(a + b) <= values.keys():
        return {"issue": "simulation"}
    menu, _, sd = context
    best = None
    margin = 0.0
    for i, win in enumerate(menu.index):
        check = robust.separation([values[k] for k in a], [values[k] for k in b], i, sd)
        if check["margin"] > margin:
            margin = check["margin"]
            best = {
                "issue": None,
                "margin": margin,
                "test": asdict(menu.index[win]),
                "location": asdict(win),
                "higher": "left" if check["low"] > 0 else "right",
            }
    return best or {"issue": "no_separation"}


def observe(
    context: tuple, tag: str, choice: dict, models: dict, rows: list, channel: str
) -> dict:
    """Score exactly the selected statistic and record all misses explicitly."""
    if choice["issue"]:
        return {"issue": choice["issue"]}
    left, right = parse(tag)
    menu, target, sd = context
    window, why = menu.entries[m.Test(**choice["test"])]
    if why:
        return {"issue": why}
    candidates = {k: models[k]["fitted"] for k in left + right}
    if any(p["warnings"] or not p["curves"] for p in candidates.values()):
        return {"issue": "simulation"}
    i = window.event_index
    levels = {
        k: menu.value(window, rec["curves"][i][target]) for k, rec in candidates.items()
    }
    obs = menu.value(window, rows[i]["targets"][channel])
    distances = [
        min(abs(levels[k] - obs) / sd for k in group) for group in (left, right)
    ]
    bounds = [
        (min(levels[k] for k in side), max(levels[k] for k in side))
        for side in (left, right)
    ]
    guard = max(
        1e-8, 4 * sum(max(candidates[k]["gap"] for k in side) for side in (left, right))
    )
    lo = (bounds[0][0] - bounds[1][1]) / sd
    hi = (bounds[0][1] - bounds[1][0]) / sd

    def match(tol):
        word = m.agreement(*distances, tol)
        return {"single": "left", "rival": "right"}.get(word, word)

    return {
        "issue": None,
        "test": choice["test"],
        "id": rows[i]["trajectory_id"],
        "event": i,
        "interval": [window.start, window.stop],
        "values": levels,
        "observed": obs,
        "higher": "left" if lo > guard else ("right" if hi < -guard else "uncertain"),
        "separation": max(lo, -hi, 0.0),
        "match": match(m.PRIMARY),
        "sensitivity": [match(tol) for tol in m.TOLERANCES],
    }
