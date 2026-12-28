"""At each completed pair, was an acceptable repair available in the training search?

This is descriptive replay. No validation loss or selector output enters the count.
A candidate that passed early may leave the band as lower-loss fits arrive.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import decisions, ledger, tables


def trace(cap: dict, rows: list[dict], dropped: set[str]) -> list[dict]:
    """Keep pairs intact and reduce the current accuracy floor only on admission."""
    seq = sorted(rows, key=lambda v: v["slot"])
    if not seq or len(seq) % 2:
        raise ValueError("Incomplete pair")
    old = cap["old_minimum"]
    best = None
    count = 0
    out = []
    floor = old
    for j in range(0, len(seq), 2):
        pair = seq[j : j + 2]
        if [r["slot"] for r in pair] != [
            f"new-{j // 2:02d}-{h}" for h in (0, 1)
        ] or pair[0]["graph"] != pair[1]["graph"]:
            raise ValueError("Mismatched pair or invitation order")
        for r in pair:
            count += r["calls"]
            if r["passes"] and not r["protected"]:
                raise ValueError("Not a protected pass")
            if r["protected"]:
                floor = min(floor, r["loss"])
            if r["passes"] and (best is None or r["loss"] < best["loss"]):
                best = r
        out.append(
            {
                "pairs": 1 + j // 2,
                "attempted": j + 2,
                "calls": count,
                "pass": best is not None,
                "competitive": bool(best and best["loss"] <= cap["parent_ceiling"]),
                "fixed_band": bool(best and best["loss"] <= decisions.ceiling(old)),
                "updated_band": bool(best and best["loss"] <= decisions.ceiling(floor)),
                "loss": best["loss"] if best else None,
                "best_slot": best["slot"] if best else None,
                "current_floor": floor,
                "lost_any_return": bool(best and best["slot"] in dropped),
            }
        )
    for key in ("pass", "competitive", "fixed_band", "updated_band"):
        if cap[key] != out[-1][key]:
            raise ValueError("Changed endpoint")
    if cap["best_loss"] != out[-1]["loss"] or cap["union_minimum"] != floor:
        raise ValueError("Different numerical minimum")
    return out


def data(book: dict) -> tuple[list[dict], list[dict]]:
    slots = defaultdict(list)
    unmatched = defaultdict(set)
    keys = ("panel", "system", "parent", "method")

    def mark(r):
        return tuple(r[k] for k in keys)

    for r in book["attempts"]:
        slots[mark(r)].append(r)
    for r in book["findings"]:
        if r["lost_returns"]:
            unmatched[mark(r)].add(r["slot"])
    table = []
    for r in book["capacity"]:
        header = {k: r[k] for k in (*keys, "stratum", "route", "operational")}
        group = mark(r)
        table.extend(
            header | point for point in trace(r, slots.pop(group), unmatched[group])
        )
    if slots:
        raise ValueError("Orphaned attempts")
    bins = defaultdict(list)
    for r in table:
        bins[(r["panel"], r["method"], r["pairs"])].append(r)
    result = []
    for (p, method, n), v in sorted(bins.items()):
        for category, rows in tables.scopes(v).items():
            if not rows:
                continue
            counts = {
                k: sum(x[k] for x in rows)
                for k in (
                    "attempted",
                    "calls",
                    "pass",
                    "competitive",
                    "fixed_band",
                    "updated_band",
                    "lost_any_return",
                )
            }
            result.append(
                {
                    "panel": p,
                    "method": method,
                    "group": category,
                    "parents": len(rows),
                    "pairs": n,
                    **counts,
                }
            )
    return table, result


def study(root: Path, lock: str, pin: str):
    """Summarize all enrolled arms. Check every final count against the ledger."""
    rows, total = data(ledger.load(root, lock, pin))
    folder = root / "prefix"
    return ids.write(
        folder / "index.json",
        {
            "lock": lock,
            "account": pin,
            "program": ids.sha(Path(__file__)),
            "files": tables.write(
                folder, {"budget_by_parent": rows, "budget_by_group": total}
            ),
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("lock")
    cli.add_argument("account")
    a = cli.parse_args()
    with _lock(a.root / "prefix"):
        print(study(a.root, a.lock, a.account))
