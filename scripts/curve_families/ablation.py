"""Post hoc comparison of all subsets of the three fixed extra shapes.

Every policy returns a score. This descriptive experiment cannot promote
a different parent, tune the LLM or spend additional proposal calls.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import prepare, review, run, search

MENUS = {
    "".join(str(bit) for bit in mask): [
        fn for bit, fn in zip(mask, search.CURVES, strict=True) if bit
    ]
    for mask in product((0, 1), repeat=len(search.CURVES))
}
TOL = 1e-10


def summarize(tasks: dict) -> dict:
    """Each marginal comparison holds the other two shape decisions fixed."""
    if not tasks or any(set(t["policies"]) != set(MENUS) for t in tasks.values()):
        raise ValueError("Require the complete set of menus")
    groups = {}
    for tag, t in tasks.items():
        groups.setdefault(t["panel"], []).append(tag)

    def scores(m):
        return {tag: r["policies"][m]["nmse"] for tag, r in tasks.items()}

    result = {}
    for code, terms in MENUS.items():
        data = scores(code)
        result[code] = {
            "forms": terms,
            "mean": fmean(data.values()),
            "per_dataset": fmean(
                fmean(data[t] for t in tags) for tags in groups.values()
            ),
            "improvements": sum(
                v < tasks[k]["baseline"] - TOL for k, v in data.items()
            ),
            **{
                k: sum(row["policies"][code][k] for row in tasks.values())
                for k in ("fits", "calls", "screened")
            },
        }
    marginal = {}
    for i, term in enumerate(search.CURVES):
        changes = []
        for m in MENUS:
            if m[i] == "0":
                both = m[:i] + "1" + m[i + 1 :]
                before, after = scores(m), scores(both)
                changes.extend(after[k] - v for k, v in before.items())
        marginal[term] = {
            "lower": sum(d < -TOL for d in changes),
            "same": sum(abs(d) <= TOL for d in changes),
            "higher": sum(d > TOL for d in changes),
            "mean_change": fmean(changes),
        }
    return {"menus": result, "marginal": marginal}


def _one(job):
    source, target, row, control, plan, pin = job
    box = prepare.snapshot(source, row)
    tag = row["label"]
    folder = source / "controls" / tag
    ref = sealed_read(folder / "reference.json")
    if (
        ref["plan"] != content_hash([plan, tag, row])
        or ref["value"]["scores"]["nmse"] != control["initial"]
    ):
        raise ValueError("Unverified reference")
    parent = ref["value"]
    item = {}
    with _lock(target / tag):
        for mask, forms in MENUS.items():
            if mask in ("000", "111"):
                name = "small" if mask == "000" else "three_shapes"
                rec = sealed_read(folder / name / "result.json")
                if (
                    rec["artifact_sha256"] != control["arms"][name]["digest"]
                    or rec["value"]["arm"] != name
                ):
                    raise ValueError("Different source result")
            else:
                work = target / tag / mask
                work.mkdir(exist_ok=True)
                key = content_hash([pin, tag, mask, ref["artifact_sha256"]])
                # This branch binds any supplied shapes. Here they come only
                # from the fixed factorial design. No provider is queried.
                locks.stage(
                    work,
                    "result",
                    key,
                    partial(
                        run.matched,
                        work,
                        key,
                        box,
                        parent,
                        "proposed",
                        {"forms": forms},
                    ),
                )
                rec = sealed_read(work / "result.json")
            raw = rec["value"]
            if len(raw["visits"]) != search.ROUNDS or any(
                v["families"] != list(search.SEED) + forms for v in raw["visits"]
            ):
                raise ValueError("Wrong fixed families")
            stats = review._arm(box["case"], raw)
            item[mask] = {
                "nmse": stats["nmse"],
                "model": stats["model"],
                "fits": stats["solves"],
                "screened": stats["screened"],
                "calls": stats["calls"],
                "unknown_calls": stats["unknown_calls"],
                "selected": [v["family"] for v in stats["terms"]],
                "result": rec["artifact_sha256"],
            }
    print(tag, [v["nmse"] for v in item.values()], flush=True)
    return tag, {
        "baseline": control["initial"],
        "panel": review.panel(box["case"]["rows"]),
        "policies": item,
    }


def experiment(root: Path, workers: int = 1) -> dict:
    index = prepare.check(root)
    plan = sealed_read(root / "controls" / "plan.json")
    ref = sealed_read(root / "controls" / "summary.json")
    if (
        ref["plan"] != plan["artifact_sha256"]
        or plan["config"]["index"] != index["artifact_sha256"]
        or plan["code"] != run.identity()
        or tuple(plan["config"]["policies"]) != search.CONTROL
    ):
        raise ValueError("Unverified control experiment")
    folder = root / "subsets"
    with _lock(folder):
        key = locks.pin(
            folder,
            {"source": ref["artifact_sha256"], "menus": MENUS, "fixed_only": True},
            {
                "code": run.identity(),
                "local": {
                    p.name: content_hash(p.read_text())
                    for p in [Path(__file__), Path(review.__file__)]
                },
            },
        )
        jobs = [
            (root, folder, row, ref["cases"][row["label"]], ref["plan"], key)
            for row in index["tasks"].values()
            if "label" in row
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = dict(pool.map(_one, jobs))
        return sealed_write(
            folder / "summary.json", {"plan": key, "tasks": tasks, **summarize(tasks)}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    results = experiment(args.root, args.workers)
    print(json.dumps(results["marginal"], indent=2))
    print(results["artifact_sha256"])
