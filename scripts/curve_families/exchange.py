"""Exchange placeholder families between prompts, never transferring observations.

Each row reruns the same constrained search on the recipient's training
events. The diagonal comes from the original, separately verified arm.
All other cells are diagnostics, never candidates for the recipient.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import fit, prepare, review, run, search

TOL = 1e-10


def comparison(costs: dict[str, dict[str, float]], groups: dict[str, str]) -> dict:
    """Give each distinct set of training arrays equal recipient and donor weight."""
    by_group = defaultdict(list)
    if set(costs) != set(groups):
        raise ValueError("Missing recipients")
    for tag, group in groups.items():
        if set(costs[tag]) != set(groups) or any(
            v < 0 or not isfinite(v) for v in costs[tag].values()
        ):
            raise ValueError("Expected the full finite matrix")
        by_group[group].append(tag)
    if len(by_group) < 2:
        raise ValueError("No distinct donor panel")
    rows = {}
    for tag, row in costs.items():
        foreign = [
            fmean(row[k] for k in ids)
            for group, ids in by_group.items()
            if group != groups[tag]
        ]
        own, transfer = row[tag], fmean(foreign)
        rows[tag] = {
            "own": own,
            "other_panels": transfer,
            "other_requests": fmean(v for k, v in row.items() if k != tag),
            "gain": transfer - own,
        }
    by_panel = {
        key: {
            k: fmean(rows[t][k] for t in ids) for k in ("own", "other_panels", "gain")
        }
        for key, ids in by_group.items()
    }

    def counts(items):
        gains = [v["gain"] for v in items.values()]
        return {
            "own": fmean(v["own"] for v in items.values()),
            "other_panels": fmean(v["other_panels"] for v in items.values()),
            "lower": sum(g > TOL for g in gains),
            "tied": sum(abs(g) <= TOL for g in gains),
            "higher": sum(g < -TOL for g in gains),
        }

    return {
        "rows": rows,
        "variants": counts(rows),
        "panels": counts(by_panel),
        "by_panel": by_panel,
    }


def _verified(source: Path):
    index = prepare.check(source)
    generated = source / "generated"
    plan = sealed_read(generated / "plan.json")
    runs = sealed_read(generated / "summary.json")
    ideas = run.suggestions(source, index)
    labels = [r["label"] for r in index["tasks"].values() if "label" in r]
    if (
        not plan["training_only"]
        or runs["plan"] != plan["artifact_sha256"]
        or plan["code"] != run.identity()
        or plan["config"]
        != {
            "index": index["artifact_sha256"],
            "policies": list(search.GENERATED),
            "proposals": ideas,
            "visits": search.ROUNDS,
            "starts": 2,
            "cap": fit.CALLS,
        }
        or len(set(labels)) != len(labels)
        or set(ideas) != set(runs["cases"])
    ):
        raise ValueError("Unmatched original replies or fits")
    return index, runs, ideas


def _one(job):
    source, output, row, base, plan, ideas, pin = job
    tag = row["label"]
    box = prepare.snapshot(source, row)
    stored = source / "generated" / tag
    reference = sealed_read(stored / "reference.json")
    parent = reference["value"]
    if (
        reference["plan"] != content_hash([plan, tag, row])
        or parent["scores"]["nmse"] != base["initial"]
    ):
        raise ValueError("Unmatched parent")

    result = {}
    with _lock(output / tag):
        for donor, idea in ideas.items():
            if donor == tag:
                record = sealed_read(stored / "proposed" / "result.json")
                if record["artifact_sha256"] != base["arms"]["proposed"][
                    "digest"
                ] or record["plan"] != content_hash(
                    [plan, tag, "proposed", idea, parent]
                ):
                    raise ValueError("Inconsistent original result")
            else:
                folder = output / tag / donor
                folder.mkdir(exist_ok=True)
                key = content_hash([pin, tag, donor, reference["artifact_sha256"]])
                # The only information passed from another problem is the shapes.
                forms = {"forms": idea["forms"]}
                work = partial(run.matched, folder, key, box, parent, "proposed", forms)
                locks.stage(folder, "result", key, work)
                record = sealed_read(folder / "result.json")
            value = record["value"]
            expected = list(search.families("proposed", 0, tuple(idea["forms"])))
            if (
                value["arm"] != "proposed"
                or len(value["visits"]) != (search.ROUNDS if idea["forms"] else 0)
                or any(v["families"] != expected for v in value["visits"])
            ):
                raise ValueError("Different family menu or search budget")
            stats = review._arm(box["case"], value)
            if donor == tag and any(
                stats[k] != base["arms"]["proposed"][k] for k in ("nmse", "solves")
            ):
                raise ValueError("Unmatched diagonal score or fit count")
            result[donor] = {
                k: stats[k]
                for k in (
                    "nmse",
                    "nmse16",
                    "solves",
                    "screened",
                    "calls",
                    "unknown_calls",
                    "masked_replays",
                    "max_scaled_change",
                )
            } | {
                "digest": record["artifact_sha256"],
                "terms": [q["family"] for q in stats["terms"]],
            }
            print(tag, donor, stats["nmse"], stats["solves"], flush=True)
    return tag, {"panel": review.panel(box["case"]["rows"]), "donors": result}


def _identity() -> dict:
    return {
        "fitter": run.identity(),
        "review": content_hash(Path(review.__file__).read_text()),
        "driver": content_hash(Path(__file__).read_text()),
    }


def exchange(source: Path, root: Path, workers: int = 1) -> dict:
    index, runs, ideas = _verified(source)
    rows = [item for item in index["tasks"].values() if "label" in item]
    if len(rows) != len(ideas) or len(rows) < 2:
        raise ValueError("Need unique requests for multiple recipients")
    code = _identity()
    with _lock(root):
        pin = locks.pin(
            root,
            {"source": runs["artifact_sha256"], "requests": ideas, "tolerance": TOL},
            code,
        )
        jobs = [
            (source, root, row, runs["cases"][row["label"]], runs["plan"], ideas, pin)
            for row in rows
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            records = dict(pool.map(_one, jobs))
        if code != _identity() or (index, runs, ideas) != _verified(source):
            raise ValueError("Study changed during fitting")
        data = {
            t: {k: v["nmse"] for k, v in r["donors"].items()}
            for t, r in records.items()
        }
        groups = {k: r["panel"] for k, r in records.items()}
        return sealed_write(
            root / "summary.json",
            {"plan": pin, "tasks": records, "comparison": comparison(data, groups)},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    result = exchange(**vars(cli.parse_args()))
    print(result["comparison"]["panels"], result["artifact_sha256"])
