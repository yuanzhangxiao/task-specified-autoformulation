"""Render the same fitted equations and public scales after locking decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.feedback_paths import equations
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.process_evidence import review
from scripts.route_replay import api

from . import fixed, transfer


def render(group, slot: str) -> dict:
    case = group.case
    if slot == "parent":
        parent = api.load_parent(
            group.src.original.replay / "parents" / case.key, group.old["parent"]
        )
        text = equations.parent(case.brief, parent)
        if not text:
            raise ValueError("Missing inherited equation")
        return {k: text[k] for k in ("axes", "equations", "starts")}
    return review.render(case.brief, case.data.info, group.fits[slot])


def export(root: Path, base: Path) -> str:
    panel = fixed.load(root / "fixed", transfer.PRIMARY)
    catalog = {}
    for code, _, bundle, _ in fixed.records(base):
        catalog[code] = {
            slot: render(bundle.group, slot) for slot in panel[code]["models"]
        }
    return ids.write(
        root / "catalog.json",
        locks.plain(
            {
                "fixed": transfer.PRIMARY,
                "source": ids.sha(Path(__file__)),
                "labels": ids.sha(Path(review.__file__)),
                "equations": ids.sha(Path(equations.__file__)),
                "tasks": catalog,
            }
        ),
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, default=Path("output"))
    args = p.parse_args()
    print("Catalog", export(args.root, args.base))
