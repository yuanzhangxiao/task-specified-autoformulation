"""Independently compare previously published winners after the three runs."""

import argparse
import json
from pathlib import Path

from scripts.ordered_assessment.storage import read


def verify(original: dict, new: dict) -> dict:
    """Old results are for audit only and never enter fit_study."""
    if (
        original["config"]["method"] != new["config"]["method"]
        or original["tasks"].keys() != new["tasks"].keys()
        or not new["tasks"]
    ):
        raise ValueError("Incompatible public releases")
    settings = labels = present = 0
    for k, task in original["tasks"].items():
        if len(task["folds"]) != 2:
            raise ValueError("Missing reference fold")
        for idx, (f, g) in enumerate(zip(task["folds"], new["tasks"][k], strict=True)):
            if g["index"][1] != idx or g["arms"]["full"]["settings"] != f["trials"]:
                raise ValueError("Changed fit grid")
            settings += f["trials"]
            winners = g["finalists"]
            requested = {}
            for arm, a in f["arms"].items():
                requested[arm + "/parent"] = a["parent"]
                for name, item in a["against"].items():
                    requested[arm + "/opponent/" + name] = item["rival"]
            if {
                n: t
                for n, t in winners["choices"].items()
                if not n.startswith("pattern/")
            } != requested:
                raise ValueError("Changed model choice or coverage")
            for tag in requested.values():
                labels += 1
                if tag:
                    present += 1
                    old = f["selected"][tag]
                    current = winners["fits"][tag]
                    if any(current[x] != old[x] for x in current if x != "predictions"):
                        raise ValueError("Changed numerical fit")
    return {
        "tasks": len(new["tasks"]),
        "settings": settings,
        "queries": labels,
        "covered": present,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("original_sha")
    parser.add_argument("new", type=Path)
    parser.add_argument("new_sha")
    a = parser.parse_args()
    print(json.dumps(verify(read(a.original, a.original_sha), read(a.new, a.new_sha))))
