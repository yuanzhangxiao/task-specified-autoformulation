"""Descriptive training comparisons from verified results. No policy decisions."""

from __future__ import annotations

import argparse
import re
import statistics
from collections import Counter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids

from . import run


def _edges(rec: dict) -> dict:
    return {
        (edge["source"], edge["target"]): edge["sign"]
        for edge in rec["edges"]
        if edge["active"]
    }


def row(base: dict, saved: dict) -> dict:
    """Keep qualification transitions out of the paired-loss denominator."""
    new, audit = saved["result"], saved["diagnostic"]
    run._validate(base, new, audit)
    prior_ok, after_ok = not base["issues"], not new["issues"]
    old_loss = base["loss"] if prior_ok else None
    new_loss = new["loss"] if after_ok else None
    if prior_ok and (not after_ok or new_loss > old_loss):
        raise ValueError("Qualified endpoint was lost")
    relative = (old_loss - new_loss) / old_loss if old_loss else None
    vanished, reversed_sign = [], []
    if prior_ok:
        old, now = _edges(base), _edges(new)
        vanished = [list(e) for e in sorted(old.keys() - now.keys())]
        reversed_sign = [
            list(e)
            for e in sorted(old.keys() & now.keys())
            if {old[e], now[e]} == {"+", "-"}
        ]
    return {
        "before": old_loss,
        "after": new_loss,
        "relative_reduction": relative,
        "source": audit["from"].split("/")[0],
        "original_issues": base["issues"],
        "remaining_issues": new["issues"],
        "inactive": vanished,
        "opposite": reversed_sign,
        "physical": saved["physical"],
        "original_work": base["work"],
        "added": audit["added"],
        "full_stops": {
            route: audit[route]["stages"]["full"]["status"]
            for route in ("continue", "restart")
        },
    }


def aggregate(rows: list[dict]) -> dict:
    """One row per slot for a logical arm or per receipt for physical work."""
    qualified = [r for r in rows if r["before"] is not None]
    ratios = [r["relative_reduction"] for r in qualified if r["before"] > 0]
    after = sum(r["after"] is not None for r in rows)
    return {
        "slots": len(rows),
        "originally_qualified": len(qualified),
        "finally_qualified": after,
        "newly_qualified": after - len(qualified),
        "improved": sum(r["before"] > r["after"] for r in qualified),
        "relative_denominator": len(ratios),
        "median_relative_reduction": statistics.median(ratios) if ratios else None,
        "at_least_ten_percent": sum(v >= 0.1 for v in ratios),
        "paired_any_inactive": sum(bool(r["inactive"]) for r in qualified),
        "paired_any_reversed": sum(bool(r["opposite"]) for r in qualified),
        "origins": dict(Counter(r["source"] for r in rows)),
        "remaining_by_issue": dict(
            Counter(s for r in rows for s in r["remaining_issues"])
        ),
        "cost": {
            field: {k: sum(r[field][k] for r in rows) for k in run.recovery.ZERO}
            for field in ("original_work", "added")
        },
        "full_stops": {
            route: dict(Counter(r["full_stops"][route] for r in rows))
            for route in ("continue", "restart")
        },
    }


def read(root: Path, pin: str, old: Path, joint: Path | None) -> dict:
    """Check the complete seal chain after the numerical replay."""
    mode = "history" if joint is None else "both"
    main = ids.read(root / ("history.json" if joint is None else "manifest.json"), pin)
    checked = sealed_read(root / f"{mode}-verified.json")
    if (
        checked["manifest"] != pin
        or checked["audits"].keys() != main["physical"].keys()
    ):
        raise ValueError("Missing corresponding verification")
    asked = ids.read(root / f"{mode}-invitations.json", main["invitations"])
    if (
        asked["tasks"].keys() != main["tasks"].keys()
        or main["plan"] != asked["plan"]
        or main["plan"] != ids.content_hash(run.method())
        or asked["joint"] != main["joint"]
    ):
        raise ValueError("Different panel")
    entries, systems, unique = {}, {}, {}
    groups = {"H": old / "fits"}
    if joint is not None:
        groups["J"] = joint
    for task, roster in asked["tasks"].items():
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]+/full", task)
            or groups.keys() != roster["rosters"].keys()
            or roster["slots"].keys() != main["tasks"][task].keys()
        ):
            raise ValueError("Different roster")
        entries[task], systems[task] = {}, {}
        for arm, names in roster["rosters"].items():
            run.ledger._names(names)
            arm_records = {}
            for name in names:
                base, token = roster["slots"][name]
                filename = task + "/" + name + ".json"
                receipt = ids.read(groups[arm] / filename, base)
                saved = ids.read(root / filename, main["tasks"][task][name])
                if (
                    saved["base"] != base
                    or saved["key"] != task
                    or saved["slot"] != name
                    or saved["physical"] != token
                    or saved["receipt"] != main["physical"][token]
                ):
                    raise ValueError("Misaligned result")
                original = receipt["result"]
                for kind, candidate in (
                    ("base", original),
                    ("returned", saved["result"]),
                ):
                    if checked["audits"][token][kind] != 2 * int("theta" in candidate):
                        raise ValueError("Incorrect verification coverage")
                item = row(original, saved)
                arm_records[name] = item
                if unique.setdefault(token, item) != item:
                    raise ValueError("Inconsistent duplicate")
            entries[task][arm] = arm_records
            systems[task][arm] = aggregate(list(arm_records.values()))
    if unique.keys() != main["physical"].keys():
        raise ValueError("Unreported computation")
    by_arm = {
        arm: aggregate([r for a in entries.values() for r in a[arm].values()])
        for arm in groups
    }
    return {
        "manifest": pin,
        "replay": checked[ids.DIGEST],
        "source": ids.sha(Path(__file__)),
        "physical": aggregate(list(unique.values())),
        "verification_audits": sum(sum(a.values()) for a in checked["audits"].values()),
        "arms": by_arm,
        "systems": systems,
        "rows": entries,
    }


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("old", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--joint", type=Path)
    args = parser.parse_args()
    report = read(args.root, args.pin, args.old, args.joint)
    final = ids.write(args.destination, report)
    print(final[ids.DIGEST])


if __name__ == "__main__":
    cli()
