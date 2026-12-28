"""Post hoc training diagnostic. Re-select each repair in isolation.

No siblings, no validation, no extra optimizer calls and no votes in the study.
Separately lift only the *final* protection filter on the same tried endpoints.
This comparator is not a rerun of construction without scientific constraints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import choices, decisions, experiment, forecast, guard, ledger, panels, tables


def isolated(parent: dict, records: dict, covered: bool) -> dict:
    """Apply the ordinary rule with just this parent and its fitted descendants."""
    label = "input"
    if label in records or parent["grade"] not in decisions.FAILURES:
        raise ValueError("Expected a failed parent distinct from its repairs")
    available = {k: v["assessment"] for k, v in records.items() if v["assessment"]}
    children = choices.protected(records)
    pool = {label: parent} | children
    choice = decisions.select(pool, covered)
    best = choice["complete"]["primary"]
    winner = pool[best["key"]]
    changes = decisions.differences(parent["checks"], winner["checks"])
    if not changes["protected"]:
        raise ValueError("Selected repair lost a prior finding")
    passed = [v["loss"] for v in children.values() if v["grade"] == "supported"]
    floor = min(v["loss"] for v in pool.values())
    limit = decisions.ceiling(floor)
    in_band = bool(passed and min(passed) <= limit)
    if best["supported"] != (covered and in_band):
        raise ValueError("Inconsistent endorsement")
    expanded = {label: parent} | available
    raw = decisions.select(expanded, covered)["complete"]["primary"]
    other = expanded[raw["key"]]
    diff = decisions.differences(parent["checks"], other["checks"])
    return {
        "parent_loss": parent["loss"],
        "protected": len(children),
        "any_pass": bool(passed),
        "pass_loss": min(passed) if passed else None,
        "pass_in_band": in_band,
        "band_ceiling": limit,
        "choice": best["key"],
        "selected_grade": winner["grade"],
        "selected_loss": winner["loss"],
        "complete_reading": covered,
        "endorsed": best["supported"],
        "newly_passed": len(changes["passed"]),
        "conflict_to_unresolved": len(changes["softened"]),
        "unfiltered_choice": raw["key"],
        "unfiltered_grade": other["grade"],
        "unfiltered_loss": other["loss"],
        "unfiltered_lost": len(diff["lost"]),
        "unfiltered_conflicts_added": len(diff["new_conflicts"]),
    }


def replay(root: Path, lock: str, data: dict) -> list[dict]:
    """Re-read sealed proposals and results without opening trajectory labels."""
    book, _ = forecast.assigned(root, lock)
    index, parents, _ = experiment.read(root, book["selection"])
    extra = guard.load(root, index, book["selection"], book["supplement"])
    rows, loaded = [], {}
    for d in data["capacity"]:
        name, method = d["parent"], d["method"]
        k = d["panel"] + "/" + d["packet"]
        if k not in loaded:
            loaded[k] = panels.read(root / "enroll", k, parents[k])
        p = loaded[k]
        slots, _ = choices.trials(root, index, p, name, method, extra)
        origin = p["rows"][name]
        row = isolated(origin, slots, p["covered"])
        if (
            origin["grade"] != d["starting_grade"]
            or row["protected"] != d["admissions"]
            or row["any_pass"] != bool(d["passes"])
        ):
            raise ValueError("Mismatch with the full-pool accounting")
        fields = (
            "panel",
            "system",
            "parent",
            "operational",
            "route",
            "starting_grade",
            "method",
        )
        rows.append({f: d[f] for f in fields} | row)
    return rows


def study(root: Path, lock: str, pin: str) -> str:
    data = ledger.load(root, lock, pin)
    dest = root / "isolated"
    rows = replay(root, lock, data)
    return ids.write(
        dest / "index.json",
        {
            "lock": lock,
            "account": pin,
            "source": ids.sha(Path(__file__)),
            "files": tables.write(dest, {"one_parent": rows}),
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("lock")
    cli.add_argument("account")
    a = cli.parse_args()
    with _lock(a.root / "isolated"):
        print(study(a.root, a.lock, a.account))
