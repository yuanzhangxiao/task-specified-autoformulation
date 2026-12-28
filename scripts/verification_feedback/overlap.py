"""How much of an apparent repair advantage survives removal of previously seen graphs?

Keep the observed admission decisions and loss bands fixed. This diagnostic is not a
new run. It allocates no replacement starts and cannot influence model selection.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import decisions, ledger, tables


def counts(parent: dict, rows: list[dict], selected: str | None) -> dict:
    """Identify actual graph novelty and whether the fixed method tried that start."""
    if sum(x["eligible"] for x in rows) != parent["eligible"]:
        raise ValueError("Incomplete numeric accounting")
    picks = [r for r in rows if r["slot"] == selected]
    if selected and (len(picks) != 1 or not picks[0]["protected"]):
        raise ValueError("Unknown or inadmissible forecast")
    floor = decisions.ceiling(parent["union_minimum"])
    good = [r for r in rows if r["passes"]]
    eligible = [r for r in good if r["loss"] <= floor]
    if len(good) != parent["passes"] or bool(eligible) != parent["updated_band"]:
        raise ValueError("Different accuracy band or support")
    return {
        "any_pass": bool(good),
        "competitive": any(r["competitive"] for r in good),
        "in_band": bool(eligible),
        "new_pass": any(not r["prior_graph"] for r in good),
        "new_competitive": any(not r["prior_graph"] and r["competitive"] for r in good),
        "new_in_band": any(not r["prior_graph"] for r in eligible),
        "passes_outside_fixed_calls": any(not r["in_static_calls"] for r in eligible),
        "passes_outside_fixed_graphs": any(not r["in_static_graphs"] for r in eligible),
        "selected_child": bool(picks),
        "selected_child_tried_by_fixed": bool(picks and picks[0]["in_static_calls"]),
        "selected_child_graph_absent": bool(picks and not picks[0]["prior_graph"]),
    }


def analyze(data):
    forecasts = {
        (v["panel"], v["system"], v["method"]): v["chosen"]
        for v in data["decisions"]
        if v["selected_from"] == "new"
    }
    attempts = defaultdict(list)

    def key(r):
        return (r["panel"], r["system"], r["method"], r["parent"])

    for r in data["attempts"]:
        attempts[key(r)].append(r)
    rows, summary = [], []
    groups = defaultdict(list)
    for parent in data["capacity"]:
        panel, system, method, _ = key(parent)
        pick = (
            forecasts.pop((panel, system, method), None)
            if parent["operational"]
            else None
        )
        row = counts(parent, attempts.pop(key(parent)), pick)
        detail = {
            k: parent[k]
            for k in (
                "panel",
                "system",
                "method",
                "parent",
                "operational",
                "route",
                "stratum",
            )
        }
        rows.append(detail | row)
        groups[panel, method].append(detail | row)
    if attempts or forecasts:
        raise ValueError("Incomplete provenance")
    counts_keys = (
        set(rows[0])
        - {"panel", "system", "method", "parent", "operational", "route", "stratum"}
        if rows
        else set()
    )
    for (panel, method), members in sorted(groups.items()):
        for stratum, subset in tables.scopes(members).items():
            if subset:
                summary.append(
                    {
                        "panel": panel,
                        "method": method,
                        "group": stratum,
                        "parents": len(subset),
                        **{k: sum(v[k] for v in subset) for k in sorted(counts_keys)},
                    }
                )
    return rows, summary


def study(root: Path, lock: str, pin: str):
    rows, summary = analyze(ledger.load(root, lock, pin))
    dest = root / "overlap"
    return ids.write(
        dest / "index.json",
        {
            "lock": lock,
            "ledger": pin,
            "source": ids.sha(Path(__file__)),
            "files": tables.write(dest, {"overlap": summary, "by_parent": rows}),
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("lock")
    cli.add_argument("account")
    a = cli.parse_args()
    with _lock(a.root / "overlap"):
        print(study(a.root, a.lock, a.account))
