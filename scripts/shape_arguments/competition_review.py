"""Evaluate the exploratory six-slot replay after its assignments and fits."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import assess, search, verify

from . import assessment, competition, metrics, panel, policies, validity


def one(i: int, record: dict) -> dict:
    """Keep training assignments immutable and use both integration checks."""
    box = record["box"]
    assessment.check_rows(i, box)
    train = search.Training.make(record)
    law = panel.draw()[i]
    fresh = panel.simulate(i, forecast=True)
    obs = np.array([r["targets"]["y"] for r in fresh])
    inputs = [np.array([r["inputs"][k] for r in fresh]) for k in ("u", "v")]
    layouts = tuple(assess._layout(box, fresh, k) for k in (32, 64))
    decisions, cache = {}, {}
    for j, arms in record["competition"].items():
        decisions[j] = {}
        for m, item in arms.items():
            model = item["model"]
            key = content_hash(model)
            if key not in cache:
                sc = assess._score(
                    model, law, train.problem, layouts, obs, box["scale"]
                )
                if sc["status"] == "ok":
                    if any(validity.witness(layouts[1], t) for t in model["terms"]):
                        sc = {"status": "pole", "nmse": None}
                    else:
                        check = verify.rk4(
                            np.array(fresh[0]["time"]), *inputs, obs[:, 0], model
                        )
                        sc["rk4"] = float(
                            np.mean(((check[:, 1:] - obs[:, 1:]) / box["scale"]) ** 2)
                        )
                cache[key] = sc
            decisions[j][m] = item | {
                "menu": record["chosen"][j][m],
                "score": cache[key],
            }
    return decisions


def _worker(job: tuple) -> tuple[str, dict]:
    folder, pin, i, name, r = job
    return name, locks.stage(folder, name, content_hash([pin, name]), lambda: one(i, r))


def summarise(saved: dict, rows: dict) -> dict:
    """Average internally over requests and separately over random permutations."""
    if set(rows) != set(saved):
        raise ValueError("Different sets of equations")
    alternatives = {}

    def average(v):
        return fmean(v) if v and None not in v else None

    for k, draws in rows.items():
        original = saved[k]["means"]
        out = {}
        for label, arms in (("compete", ("lm_shape",)), ("shuffle", policies.NULLS)):
            decisions = [d[m] for d in draws.values() for m in arms]
            ops = [d["score"] for d in decisions]
            out[label] = average([score["nmse"] for score in ops])
            out[label + "_rk4"] = average([score.get("rk4") for score in ops])
            out[label + "_offered"] = sum(d["promoted"] > 0 for d in decisions)
            out[label + "_retained"] = sum(d["retained"] > 0 for d in decisions)
            out[label + "_count"] = len(decisions)
            out[label + "_failed"] = sum(score["status"] != "ok" for score in ops)
        for m in ("library_shape", "library_combined"):
            out[m] = original[m]
        extras = saved[k]["op"] not in policies.LIBRARY
        out["class"] = (
            "nested" if saved[k]["rank"] is None else "outside" if extras else "inside"
        )
        alternatives[k] = out
    groups = {}
    for g in ("all", "inside", "outside", "nested"):
        part = {k: v for k, v in alternatives.items() if g == "all" or v["class"] == g}
        if not part:
            continue
        comparisons = {}
        for m in ("library_shape", "library_combined", "shuffle"):
            pairs = [
                (saved[k]["block"], v["compete"], v[m])
                for k, v in part.items()
                if v["compete"] is not None and v[m] is not None
            ]
            comparisons[m] = metrics.pairing(pairs)
        groups[g] = {
            "cases": len(part),
            "comparisons": comparisons,
            **{
                key: (
                    sum(v[key] for v in part.values())
                    if key.endswith(("_offered", "_retained", "_count", "_failed"))
                    else average([v[key] for v in part.values()])
                )
                for key in out
                if key != "class"
            },
        }
    return {"summary": groups, "case_means": alternatives}


def run(root: Path, workers: int) -> dict:
    index, records = competition.execute(root)
    scores = sealed_read(root / "scores.json")
    folder = root / "competition" / "evaluation"
    with _lock(folder):
        pin = locks.pin(
            folder,
            {
                "training": index["artifact_sha256"],
                "comparator": scores["artifact_sha256"],
            },
            {
                "code": content_hash(
                    [
                        assessment.identity(),
                        Path(__file__).read_text(),
                        Path(verify.__file__).read_text(),
                    ]
                )
            },
        )
        jobs = [(folder, pin, i, k, r) for i, (k, r) in enumerate(records.items())]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = dict(pool.map(_worker, jobs))
        summary = summarise(scores["value"]["cases"], rows)
        return sealed_write(
            folder / "scores.json",
            {
                "plan": pin,
                **summary,
                "index": {k: content_hash(v) for k, v in rows.items()},
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.workers)["summary"]["all"], indent=2))
