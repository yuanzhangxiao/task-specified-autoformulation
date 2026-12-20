"""Retrospective timing bounds on verified public-training rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.forecast_all.score import _scales
from scripts.graph_extrapolation.train import execute
from scripts.graph_release import locks, release
from scripts.graph_supplement import data

from . import bounds

DEPTH = 3


def inputs(root, comparison, assignment, path):
    panel = data.Panel(root, comparison, assignment == "command")
    name = path.name
    rows = {q["trajectory_id"]: q for q in release.packet(path)[1]}
    labels = panel.packet(name, rows)
    todo = {}
    for fold in sorted({v["fold"] for v in labels.values()}):
        sd = _scales([v for k, v in rows.items() if labels[k]["fold"] != fold])
        filename = "forecasts.json" if panel.grouped else "curves.json"
        saved = sealed_read(panel.curves / name / fold / filename)["value"]
        for eid, record in saved.items():
            row = rows[eid]
            held = labels[eid]
            if held["fold"] != fold or eid in todo:
                raise ValueError("Different or repeated assignment")
            old = record["attempts"][record["methods"]["prior"]]["predicted"]
            nmse = panel.index[name, eid]["scores"]["prior"]["nmse"]
            data.verify(row, old, sd, nmse)
            curves = {"prior": old, "selected": held["default"]}
            if "candidates" in held:
                curves.update(held["candidates"])
                curves["nested"] = curves[held["choices"]["nested"]]
            todo[eid] = {
                "sd": sd,
                "t": row["time"],
                "observed": row["targets"],
                "curves": curves,
                "fold": fold,
            }
    if todo.keys() != rows.keys():
        raise ValueError("Incomplete timing audit")
    return panel.digests, todo


def one(item):
    """Share exact duplicate computations, using one common clock per curve."""
    records = {}
    saved = {}
    t = item["t"]
    for label, curve in item["curves"].items():
        table = {}
        fractions = [0.05, 1.0]
        if label in ("v3", "v4", "nested"):
            fractions.extend((0.01, 0.10, 0.15))
        key = content_hash(curve)
        for f in fractions:
            if (key, f) not in saved:
                b = bounds.bracket(
                    t,
                    item["observed"],
                    curve,
                    item["sd"],
                    width=f * (t[-1] - t[0]),
                    depth=DEPTH,
                )
                saved[key, f] = {
                    "original": b.unaltered,
                    "lower": b.lower,
                    "upper": b.upper,
                    "clock_sha256": content_hash(list(b.clock)),
                    "max_displacement": max(
                        abs(a - r) for a, r in zip(t, b.clock, strict=True)
                    ),
                }
            table[str(f)] = saved[key, f]
        records[label] = table
    return {"fold": item["fold"], "results": records}


def means(items):
    """Average before reporting the irreducible fraction, with no event trimming."""
    arms = next(iter(items.values()))["results"]
    if any(r["results"].keys() != arms.keys() for r in items.values()):
        raise ValueError("Incomplete coverage for an arm")
    summary = {}
    for label, rows in arms.items():
        block = {}
        for f in rows:
            values = [v["results"][label][f] for v in items.values()]
            scores = {
                m: fmean(x[m] for x in values) for m in ("original", "lower", "upper")
            }
            scores["max_width"] = max(x["upper"] - x["lower"] for x in values)
            block[f] = scores
        summary[label] = block
    return summary


def work(out, tag, key, item):
    with _lock(out / tag):
        v = locks.stage(out / tag, "timing", key, lambda: one(item))
        return tag, v


def study(root, comparison, paths, out, assignment, workers):
    if (
        not paths
        or len({p.name for p in paths}) != len(paths)
        or assignment not in ("event", "command")
    ):
        raise ValueError("Require a named omission study and distinct packets")
    if any(
        out.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(out.resolve())
        for p in (root, comparison, *paths)
    ):
        raise ValueError("Use an independent timing directory")
    with _lock(out):
        batch = [
            (p.name, *inputs(root, comparison, assignment, p)) for p in sorted(paths)
        ]
        source = {p: [digests, content_hash(tasks)] for p, digests, tasks in batch}
        code = {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(bounds.__file__), Path(data.__file__)]
        }
        pin = locks.pin(
            out, {"assignment": assignment, "depth": DEPTH, "source": source}, code
        )
        packets = {}
        for name, _, tasks in batch:
            ids = {eid: content_hash([name, eid]) for eid in tasks}
            jobs = [
                (out, ids[eid], content_hash([pin, name, eid]), item)
                for eid, item in sorted(tasks.items())
            ]
            result = execute(work, jobs, workers)
            ordered = {eid: result[k] for eid, k in ids.items()}
            packets[name] = {"events": ordered, "means": means(ordered)}
            print(name, len(ordered), flush=True)
        return sealed_write(
            out / "bounds.json",
            {"study": pin, "scope": "post_score_only", "packets": packets},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "comparison", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--assignment", choices=["event", "command"], required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("paths", type=Path, nargs="+")
    print(study(**vars(p.parse_args()))["artifact_sha256"])
