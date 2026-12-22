"""Replay training-only transfer models with post-start targets hidden."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import review
from scripts.graph_release import locks

from . import transfer

METHODS = ("parent", "refit", *transfer.ARMS)


def _one(folder: Path, entry: dict) -> dict:
    record = entry["fit"]
    case = entry["box"]["case"]
    initial = sealed_read(folder / "initial.json")["value"]
    base = review.replay(case, case["spec"], initial["curves"], initial["scores"])
    scores = {"parent": base | {"nmse": record["parent"], "expression": None}}
    keys = {
        "refit": content_hash(None),
        **{m: r["winner"] for m, r in record["arms"].items()},
    }
    solved = {}
    for m, k in keys.items():
        cached = record["runs"][k]
        if k not in solved:
            value = sealed_read(folder / ("trial-" + k + ".json"))["value"]
            if (
                value["status"] != cached["status"]
                or content_hash(cached["expression"]) != k
            ):
                raise ValueError("Unmatched stored fit")
            checked = base
            if value["status"] == "improved":
                solved_fit = value["evaluation"]
                if cached["nmse"] != solved_fit["scores"]["nmse"]:
                    raise ValueError("Mismatched replay loss")
                checked = review.replay(
                    case, value["model"], solved_fit["curves"], solved_fit["scores"]
                )
            solved[k] = checked | {
                "nmse": cached["nmse"],
                "expression": cached["expression"],
            }
        scores[m] = solved[k]
    menus = entry["rank"]["menus"]
    for m in transfer.ARMS:
        keys = record["arms"][m]["slots"]
        winner = record["arms"][m]["winner"]
        if winner not in (*keys, content_hash(None)):
            raise ValueError("Wrong arm")
        menu = menus[m]
        slots = [
            {
                k: item.get(k)
                for k in ("op", "template", "source", "state", "trial", "proxy")
            }
            | {
                "retained": k == winner,
                "status": record["runs"][k]["status"] if k else item["state"],
            }
            for k, item in zip(keys, menu, strict=True)
        ]
        scores[m] = scores[m] | {"slots": slots, "starts": record["arms"][m]["starts"]}
    return {
        "name": entry["name"],
        "panel": review.panel(case["rows"]),
        "target": case["target"],
        "pair": entry["rank"]["pair"],
        "scores": scores,
        "starts": sum(r["starts"] for r in record["runs"].values()),
        "status": entry["reply"]["status"],
        "usage": entry["reply"].get("usage", {}),
        "forms": entry["reply"]["forms"],
        "states": list(case["spec"]["graph"]["variable_types"]),
    }


def summarize(rows: dict) -> dict:
    panels = sorted({v["panel"] for v in rows.values()})
    result = {}
    for m in METHODS:

        def avg(field: str, method: str = m):
            return fmean(r["scores"][method][field] for r in rows.values())

        def grouped(field: str, method: str = m):
            return fmean(
                fmean(
                    r["scores"][method][field] for r in rows.values() if r["panel"] == p
                )
                for p in panels
            )

        decisions = [r["scores"][m] for r in rows.values()]
        statuses = Counter(t["status"] for r in decisions for t in r.get("slots", []))
        result[m] = {
            "nmse": avg("nmse"),
            "nmse16": avg("nmse16"),
            "panels_nmse": grouped("nmse"),
            "panels_nmse16": grouped("nmse16"),
            "changed": sum(r["expression"] is not None for r in decisions),
            "slots": dict(statuses),
            "masked_replays": sum(r["masked_replays"] for r in decisions),
            "max_refinement_change": max(r["max_scaled_change"] for r in decisions),
        }
    return {
        "cases": rows,
        "methods": result,
        "panels": len(panels),
        "starts": sum(v["starts"] for v in rows.values()),
    }


def replay(root: Path, parents: Path) -> dict:
    index, records = transfer.execute(root, parents)
    dest = root / "replay"
    dest.mkdir(exist_ok=True)
    pin = content_hash(
        [
            index["artifact_sha256"],
            Path(__file__).read_text(),
            Path(review.__file__).read_text(),
        ]
    )
    rows = {
        k: locks.stage(
            dest, k, pin, lambda key=k, item=r: _one(root / "fit" / key, item)
        )
        for k, r in records.items()
    }
    return sealed_write(dest / "scores.json", {"plan": pin, "value": summarize(rows)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("parents", type=Path)
    args = cli.parse_args()
    result = replay(args.root, args.parents)
    print(result["artifact_sha256"])
    for k, m in result["value"]["methods"].items():
        print(k, m["nmse"], m["panels_nmse"], m["changed"])
