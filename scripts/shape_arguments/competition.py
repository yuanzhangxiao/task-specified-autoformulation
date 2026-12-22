"""Exploratory competition for six slots, using only pre-fit training ranks.

The 20B operations may displace zero to three operations in the larger bank.
No language-model request is repeated. Selection reads the original training
receipts, never the primary forecast errors or the hidden equation.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import formula, profile, search

from . import audit, operations, policies, run

ARMS = ("lm_shape", *policies.NULLS)


def core(text: str) -> formula.Node:
    """Ignore only redundant exterior factors under a signed gain and intercept."""
    node = formula.compile_form(operations.bind(text, "X")).tree
    while True:
        if node.op == "neg":
            node = node.args[0]
            continue
        if node.op not in ("+", "-", "*"):
            return node
        for a, b in (node.args, node.args[::-1]):
            if "X" in b.names() and (
                (a.value is not None and (a.value != 0 or node.op != "*"))
                or (a.op == "C" and "C" not in b.names())
            ):
                node = b
                break
        else:
            return node


def choose(menu: dict, table: dict, arm: str) -> list[dict]:
    """Choose distinct operations, preferring the bank on an exact proxy tie."""
    offers = [*menu["library_shape"], *menu[arm][:3]]
    selected = {}
    for i, item in enumerate(offers):
        proposal = item["proposal"]
        if item["template"] is None or table[proposal]["status"] != "ranked":
            continue
        top = table[proposal]["ranking"][0]
        if item["template"] != top["template"]:
            raise ValueError("Unexpected slot nomination")
        key = core(proposal)
        # Process the existing six canonical expressions first. Adding a
        # scalar factor or a constant cannot buy a second slot.
        if key not in selected:
            selected[key] = (-round(top["score"], 12), i, item)
    chosen = [x[2] for x in sorted(selected.values())[: search.WIDTH]]
    if len(chosen) != search.WIDTH:
        raise ValueError("Need six distinct rankable operations")
    return chosen


def plan(entry: dict) -> dict:
    return {
        j: {m: choose(menu, entry["rankings"], m) for m in ARMS}
        for j, menu in entry["draws"].items()
    }


def solve(train: search.Training, offers: list[dict], cache: dict) -> dict:
    """Replay six previously profiled columns. Only the final subset search is new."""
    profiles = [cache[r["family"]]["fit"] for r in offers]
    cost = sum(q["evaluations"] for q in profiles)
    if len(profiles) != search.WIDTH or cost > search.WIDTH * profile.BUDGET:
        raise ValueError("Changed fit budget")
    best = search.joint(train, profiles)
    model = best["winner"]
    audit.check_terms(model, offers, train.pair)
    introduced = [r["family"] for r in offers if r["source"] != "library"]
    return {
        "model": model,
        "promoted": len(introduced),
        "retained": sum(
            t["family"] in introduced
            for t in model["terms"]
            if t["source"] == "expansion"
        ),
        "subsets": best["subsets"],
        "evaluations": cost,
    }


def _case(task: tuple) -> tuple[str, str]:
    folder, pin, k, item, slots = task

    def compute():
        bank = item["fits"]["cache"]
        train = search.Training.make(item)
        results, seen = {}, {}
        for j, arms in slots.items():
            results[j] = {}
            for m, choices in arms.items():
                key = content_hash(choices)
                if key not in seen:
                    seen[key] = solve(train, choices, bank)
                results[j][m] = seen[key]
                if seen[key]["promoted"] == 0:
                    prior = item["fits"]["draws"][j]["library_shape"]["winner"]
                    if seen[key]["model"] != prior:
                        raise ValueError("Unchanged bank gave different winner")
        return results

    value = locks.stage(folder, k, content_hash([pin, k]), compute)
    return k, content_hash(value)


def execute(root: Path, workers: int | None = None) -> tuple[dict, dict]:
    """Seal all the assignments before even loading the rank-specific profiles."""
    previous, ranked = run.execute(root, stage="rank")
    menus = {k: plan(rec["assignment"]) for k, rec in ranked.items()}
    folder = root / "competition"
    with _lock(folder):
        saved = sealed_write(
            folder / "offers.json",
            {
                "prior": previous["artifact_sha256"],
                "code": content_hash(
                    [Path(__file__).read_text(), Path(audit.__file__).read_text()]
                ),
                "menus": menus,
            },
        )
        previous, records = run.execute(root)
        pin = content_hash([previous["artifact_sha256"], saved["artifact_sha256"]])
        if workers is not None:
            jobs = [(folder, pin, k, r, menus[k]) for k, r in records.items()]
            with ProcessPoolExecutor(max_workers=workers) as pool:
                items = dict(pool.map(_case, jobs))
            sealed_write(folder / "index.json", {"plan": pin, "items": items})
        index = sealed_read(folder / "index.json")
        if index["plan"] != pin or set(index["items"]) != set(records):
            raise ValueError("Wrong competition training manifest")
        for key, r in records.items():
            fit = sealed_read(folder / (key + ".json"))
            if (
                fit["plan"] != content_hash([pin, key])
                or content_hash(fit["value"]) != index["items"][key]
            ):
                raise ValueError("Changed competition winner")
            r["chosen"] = menus[key]
            r["competition"] = fit["value"]
        return index, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    saved, _ = execute(args.root, args.workers)
    print(json.dumps({"choices": len(saved["items"]), "id": saved["artifact_sha256"]}))
