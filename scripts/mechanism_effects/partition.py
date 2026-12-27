"""Reproduce the input response as the sum of three independent path classes."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import cohort, routes

PLAN = (
    Path(__file__).resolve().parents[2] / "docs/PHASE_C_MECHANISM_EFFECTS_EXTENSION.md"
)


def method(full):
    return {
        "original": full,
        "plan": ids.sha(PLAN),
        "method": ids.sha(Path(__file__)),
        "decomposition": ids.sha(Path(routes.__file__)),
    }


def extract(group, slot, stats):
    if stats["status"] != "computed":
        return {"status": "unresolved", "reason": "missing reference"}
    s, bound, _ = group.build(slot)
    try:
        return routes.split(s, bound, stats["steps"], keep=slot in group.labels)
    except ArithmeticError as exc:
        return {"status": "unresolved", "reason": str(exc)}


def ticket(pin, key, slot, group):
    return {
        "method": pin,
        "key": key,
        "slot": slot,
        "panel": group.labels.get(slot),
    }


def generate(base: Path, archive: Path, folder: Path, full: str, *, verify=False):
    roster = cohort.load(base, archive)
    prior = cohort.read(folder / "study", full, roster)
    dest = folder / "routes"
    with _lock(dest):
        pin = ids.write(dest / "method.json", method(full))[ids.DIGEST]
        tasks = {}
        for k in sorted(roster, reverse=verify):
            group = roster[k]
            tasks[k] = {}
            for slot in sorted(prior[k], reverse=verify):
                record = cohort.receipt(
                    dest / "items",
                    ticket(pin, k, slot, group),
                    lambda g=group, t=slot, q=prior[k][slot]: extract(g, t, q),
                    verify=verify,
                )
                tasks[k][slot] = record[ids.DIGEST]
            print(k, len(tasks[k]), flush=True)
        if pin != ids.content_hash(method(full)):
            raise ValueError("Decomposition changed")
        return ids.write(dest / "manifest.json", {"method": pin, "tasks": tasks})


def load(folder, full, pin, roster):
    """Call after cohort.read to bind both the main and supplementary analysis."""
    index = ids.read(folder / "manifest.json", pin)
    plan = ids.content_hash(method(full))
    if index["method"] != plan or index["tasks"].keys() != roster.keys():
        raise ValueError("Unexpected method or system roster")
    out = {}
    for k, g in roster.items():
        if index["tasks"][k].keys() != g.old["models"].keys():
            raise ValueError("Incomplete decomposition")
        out[k] = {}
        for slot, digest in index["tasks"][k].items():
            ref = ticket(plan, k, slot, g)
            file = folder / "items" / (ids.content_hash(ref) + ".json")
            r = ids.read(file, digest)
            if r["ticket"] != ref:
                raise ValueError("Mismatched input sensitivity")
            out[k][slot] = r["computed"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("full")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    print(
        generate(args.base, args.archive, args.folder, args.full, verify=args.verify)[
            ids.DIGEST
        ]
    )
