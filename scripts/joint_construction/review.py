"""An equation-only export for an independent reader after choices are locked."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import equations
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.route_replay import api

from .training import Sources


def anonymous(entry: dict, brief, parent):
    """Remove selectors, labels, training scores, preferences and grades."""
    keys = {item["key"] for item in entry["choices"].values()}
    out = {}
    for name in sorted(keys - {"numerical_only"}):
        if name == "parent":
            eq = equations.parent(brief, parent)
            if not eq:
                raise ValueError("Missing parent equation")
            rec = {"render": eq, "parent": entry["parent"]}
        else:
            record = entry["records"][name]
            rec = {
                "render": equations.render(brief, record, entry["settings"]),
                "model": record["option"]["model"],
                "theta": record["result"]["theta"],
                "edges": record["result"]["edges"],
            }
        out[name] = rec
    return {
        "key": entry["key"],
        "packet": entry["packet"],
        "settings": entry["settings"],
        "equations": out,
    }


def export(src: Sources, pin: str):
    root = src.root / "selected"
    manifest = ids.read(root / "manifest.json", pin)
    _, briefs, parents = src.original.load()
    if set(manifest["tasks"]) != {c + "/full" for c in briefs}:
        raise ValueError("Incomplete assignments")
    panel = {}
    for key, ticket in manifest["tasks"].items():
        entry = ids.read(root / key / "selection.json", ticket)
        code = key.split("/")[0]
        if entry["parent"] != parents[key]["parent"] or entry["key"] != key:
            raise ValueError("Different public assignment")
        parent = api.load_parent(src.original.replay / "parents" / key, entry["parent"])
        panel[key] = anonymous(entry, briefs[code], parent)
    payload = locks.plain({"selection": pin, "tasks": panel})
    return ids.write(src.root / "review" / "equations.json", payload)[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("selection")
    a = p.parse_args()
    print(export(Sources.at(a.base, a.root), a.selection))
