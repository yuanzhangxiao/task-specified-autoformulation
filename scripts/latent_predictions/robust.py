"""Choose the largest guaranteed directional gap over a finite training set of fits."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.latent_hybrid import issue, search

from . import fit, lock, nearby, questions, selection, stage
from . import measurement as m


def band_members(panel: dict, rival: str, shared: bool) -> tuple:
    """Use a separate reference score per family or audit using the best overall."""
    rows = [panel[k] for k in ("single", rival)]
    if not shared:
        return tuple(nearby.eligible(group) for group in rows)
    loss = [p["nmse"] for group in rows for p in group if p["nmse"] is not None]
    if not loss:
        return [], []
    best = min(loss)
    return tuple(
        [
            p
            for p in group
            if p["nmse"] is not None
            and p["nmse"] <= best + search.band(best, p["nmse"])
        ]
        for group in rows
    )


def separation(a: list, b: list, index: int, sd: float) -> dict:
    """Exact extrema over the product of two finite sets in linear time."""
    if not a or not b:
        return {"issue": "one_or_both_missing", "margin": 0.0}
    if not sd > 0:
        raise ValueError("Positive scale required")
    x, y = ([p["values"][index] for p in group] for group in (a, b))
    lo = (min(x) - max(y)) / sd
    hi = (max(x) - min(y)) / sd
    guard = max(1e-8, 4 * sum(max(p["gap"] for p in group) for group in (a, b)))
    lower = max(lo, -hi)
    return {
        "issue": None,
        "low": lo,
        "high": hi,
        "guard": guard,
        "margin": lower if lower > guard else 0.0,
        "direction": "single"
        if lo > guard
        else ("rival" if hi < -guard else "uncertain"),
        "reversed": lo < -guard and hi > guard,
    }


def diagnostics(menu: m.Menu, panel: dict, rival: str, sd: float):
    if (
        rival == "rescaled"
        or rival not in questions.RIVALS
        or panel["windows"] != [asdict(w) for w in menu.index]
    ):
        raise ValueError("Need distinct systems and the original menu")
    result = {}
    for name, common in (("local", False), ("shared", True)):
        a, b = band_members(panel, rival, common)
        values = {w: separation(a, b, j, sd) for j, w in enumerate(menu.index)}
        result[name] = (values, [len(a), len(b)])
    return result


def decide(menu: m.Menu, tests: dict, diagnostic: dict, old: dict, pool) -> dict:
    """The secondary score never sees measured features or validation inputs."""
    bounds, totals = diagnostic["local"]
    shared, shared_counts = diagnostic["shared"]
    allowed = set(pool)
    if not allowed <= menu.entries.keys():
        raise ValueError("Incorrect proposals")

    def describe(rule: dict):
        if not rule.get("test"):
            return rule
        test = m.Test(**rule["test"])
        window = menu.entries[test][0]
        row = m.result(menu, test, tests)
        if row != rule or row["issue"]:
            raise ValueError("Training test changed")
        return row | {"local": bounds[window], "shared": shared[window]}

    pick = None
    best = 0.0
    for test, (w, _) in menu.entries.items():
        if w is None or test not in allowed or tests[w]["issue"]:
            continue
        lower = bounds[w]
        if lower["margin"] > best:
            if lower["direction"] != tests[w]["actual"]:
                raise ArithmeticError("The nominal fit must lie inside the set")
            best, pick = lower["margin"], test
    return {
        "original": describe(old),
        "protected": describe(m.result(menu, pick, tests)),
        "counts": totals,
        "shared_counts": shared_counts,
    }


def rules(
    context: tuple,
    panel: dict,
    rival: str,
    models: dict,
    original: dict,
    controls: dict,
):
    menu, _, sd = context
    tests = selection.tests_for(context, models, rival, "fitted")
    ranges = diagnostics(menu, panel, rival, sd)
    selected = {"all": decide(menu, tests, ranges, original["all"], menu.entries)}
    for mode, items in controls.items():
        roster = original["llm"][mode]
        pool = [
            m.Test(**p["test"])
            for p, t in zip(items, roster["trials"], strict=True)
            if p["verdict"] == "correct" and t["verdict"] == "correct"
        ]
        selected[mode + "_verified"] = decide(
            menu, tests, ranges, roster["verified"], pool
        )
    return selected


def prepare(
    folder: Path, choices: dict, pin: str, method: dict, data: dict, routes: dict
) -> dict:
    """Keep this exploratory design separate from the primary choice."""
    rows = nearby.read(folder, pin, choices["fits"], data)
    _, public, _ = issue.packets(method, "train")
    result = {}
    for k, r in routes.items():
        context = selection.make_menu(r, method["tasks"][r["case"]], public)
        result[k] = {}
        for kind, pkt in choices["mapping"][k].items():
            if kind == "rescaled":
                continue
            result[k][kind] = rules(
                context,
                rows[k],
                kind,
                data[k][1],
                choices["chosen"][k][kind]["fitted"],
                choices["replies"][pkt]["controls"],
            )
    return {
        "code": ids.sha(Path(__file__)),
        "decisions": choices[ids.DIGEST],
        "plan": ids.sha(
            stage.PROTOCOL.with_name("PHASE_C_LATENT_PREDICTIONS_ROBUST.md")
        ),
        "nearby": pin,
        "analysis": result,
    }


def run(folder: Path, decisions: str, pin: str):
    with _lock(folder):
        method = design.method()
        choices = lock.verify(folder, decisions, method)
        _, _, routes, data = fit.inventory(folder, choices["fits"], method)
        record = prepare(folder, choices, pin, method, data, routes)
        return ids.write(folder / "protected.json", record)[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("decisions")
    cli.add_argument("nearby")
    args = cli.parse_args()
    print(run(args.folder, args.decisions, args.nearby))
