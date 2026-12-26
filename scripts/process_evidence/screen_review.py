"""Join precommitted rankings to a separate training fit for every invited form."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from scripts.formal_evaluation import identity as ids

ORDERS = ("original", "pooled", "separate")


def winner(record: dict, budget: int) -> dict:
    """Return only the best eligible start, counting the work for failed starts."""
    rows = record["starts"]
    if [r["start"] for r in rows] != [0, 1]:
        raise ValueError("Changed start list")
    good = []
    for row in rows:
        if not 0 <= row["calls"] <= budget:
            raise ValueError("Optimization work outside matched budget")
        if row["issues"]:
            continue
        if not 0 <= row["nmse"] < math.inf:
            raise ValueError("Nonfinite training score")
        good.append(row)
    best = min(good, key=lambda r: (r["nmse"], r["start"]), default=None)
    value = (
        {
            k: best[k]
            for k in (
                "start",
                "nmse",
                "recovery",
                "absolute",
                "controlled",
                "joint",
                "pairs",
                "process",
            )
        }
        if best is not None
        else None
    )
    if (
        record["qualified"] != len(good)
        or record["best_start"] != (best and best["start"])
        or record["nmse"] != (best and best["nmse"])
    ):
        raise ValueError("Inconsistent reference score")
    return {
        "best": value,
        "eligible": len(good),
        "attempts": len(rows),
        "calls": sum(row["calls"] for row in rows),
        "issues": [row["issues"] for row in rows],
    }


def cost(out: dict, keys: list[str], order: list[str]) -> dict:
    """Describe finite training performance, keeping failed nominations in the count."""
    admitted = set(keys)
    first = next((k for k in order if k in admitted), None)
    selected = (
        None
        if first is None
        else out[first]["best"] | {"code": first, "rank": order.index(first) + 1}
    )
    return {
        "selected": selected,
        **{
            n: sum(out[k][n] for k in keys if k in out)
            for n in ("attempts", "calls", "eligible")
        },
    }


def compare(group: dict, forms: dict, budget: int) -> dict:
    """Keep identical structures and seeds in all rankings. No reranking from fits."""
    ledger = group["ledger"]
    slots = group["slots"]
    if (
        not 0 < slots <= len(ledger)
        or ledger.keys() != forms.keys()
        or any(
            len(group[o]) != len(ledger) or set(group[o]) != ledger.keys()
            for o in ORDERS
        )
    ):
        raise ValueError("Changed form collection or ranking")
    for i, key in enumerate(group["original"], 1):
        rec = ledger[key]
        form = forms[key]
        if (
            rec["spec"] != form["readout"]
            or ids.content_hash(rec["spec"]) != key
            or key != form["key"]
            or form["invitation"] != i
            or form["screen"] != rec["old"]
            or ids.content_hash(form["seeds"]) != rec["starts"]
            or len(form["seeds"]) != 2
            or bool(form["nominees"]) != (i <= slots)
        ):
            raise ValueError("Form, nomination or starting points differ")
    short = {o: group[o][:slots] for o in ORDERS}
    result = {}
    for mode in ("free", "fixed"):
        if any(
            (mode in f) != (mode == "free" or f["restriction"] == "eligible")
            for f in forms.values()
        ):
            raise ValueError("Missing or spurious fitting result")
        out = {k: winner(f[mode], budget) for k, f in forms.items() if mode in f}
        order = sorted(
            (k for k, v in out.items() if v["best"]),
            key=lambda k: (out[k]["best"]["nmse"], forms[k]["invitation"]),
        )
        ranks = {k: i for i, k in enumerate(order, 1)}
        if any(forms[k][mode]["rank"] != ranks.get(k) for k in out):
            raise ValueError("Inconsistent fitted order")
        summaries = {o: cost(out, keys, order) for o, keys in short.items()}
        result[mode] = {
            "full": cost(out, group["original"], order),
            "forms": len(out),
            "eligible_forms": len(order),
            "shortlists": summaries,
            "fits": {k: v | {"rank": ranks.get(k)} for k, v in out.items()},
        }
    return {"screen": group, "shortlists": short, "outcomes": result}


def run(folder: Path, ranking: str, coverage: Path, summary: str) -> str:
    """Refuse mixed experiments even when counts and task names happen to match."""
    index = ids.read(folder / "manifest.json", ranking)
    design = ids.read(folder / "plan.json", index["plan"])
    review = ids.read(coverage / "summary.json", summary)
    control = ids.read(coverage / "plan.json", review["plan"])["method"]["source"]
    if (
        not index["tasks"]
        or index["tasks"].keys() != review["tasks"].keys()
        or design["public"] != control["public"]
        or design["training"] != control["free"]
        or control["training_only"] is not True
        or control["clean"] is not True
    ):
        raise ValueError("Different training experiments")
    tasks = {}
    for key, stamp in sorted(index["tasks"].items()):
        group = ids.read(folder / "tasks" / key / "ranking.json", stamp)
        row = review["tasks"][key]
        if (
            group["plan"] != index["plan"]
            or group["binding"] != row["inventory"]["binding"]
        ):
            raise ValueError("Different task identities")
        roles = {f"{a['source']}-{a['target']}": a for a in group["groups"]}
        # An invited role with zero actual slots is outside a same-budget comparison.
        invited = {
            name
            for name, q in row["roles"].items()
            if any(f["nominees"] for f in q["forms"].values())
        }
        if len(roles) != len(group["groups"]) or roles.keys() != invited:
            raise ValueError("Inconsistent invited role")
        tasks[key] = {
            name: compare(a, row["roles"][name]["forms"], control["budget"])
            for name, a in roles.items()
        }
    return ids.write(
        folder / "comparison.json",
        {
            "ranking": ranking,
            "training_coverage": summary,
            "training": control["free"],
            "budget": control["budget"],
            "tasks": tasks,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for a in ("folder", "ranking", "coverage", "summary"):
        parser.add_argument(a, type=Path if a in ("folder", "coverage") else str)
    print(run(**vars(parser.parse_args())))
