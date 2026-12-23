"""Replay a completed formal run. Prior forecasts are comparators, never fit inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.formal_task import decode
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol, results
from scripts.coupled_revision.audit import panel_id
from scripts.feature_revision import readable
from scripts.forecast_all import score
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.phase_c_run import evidence
from scripts.protected_rehearsal import (
    audit,
    detached,
    policy,
    predict,
    replication,
    run,
    shapes,
)

from . import neutral, observed


def _archive(directory: Path, out: Path) -> tuple[dict, dict]:
    """Require a sealed run for every supplied arm, including the comparison."""
    summary = sealed_read(directory / "verified.json")
    manifest = sealed_read(directory / "manifest.json")
    if manifest["artifact_sha256"] != summary["manifest"] or not summary["tasks"]:
        raise ValueError("Missing verified model roster")
    replication._collect(directory)
    detached.unpack(directory / "MODELS.zip", out, manifest)
    return summary, manifest


def _curves(directory: Path, model: dict, meta: dict, schedule: list) -> list[dict]:
    """Match entire forecast records, including the auxiliary and initial inputs."""
    if len(schedule) != meta["events"] or len(schedule) != model["events"]:
        raise ValueError("Incomplete forecast coverage")
    tag = model["public"]
    vectors = [
        sealed_read(directory / "issued" / tag / f"event-{j}.json")["value"]
        for j in range(len(schedule))
    ]
    if content_hash(vectors) != meta["digest"] or any(
        v["design"] != content_hash(x) or v["fallback"]
        for v, x in zip(vectors, schedule, strict=True)
    ):
        raise ValueError(
            "Wrong training request, changed result or unexpected fallback"
        )
    return [v["predicted"] for v in vectors]


def _predict(folder: Path, tag: str, requests: list[dict], expected: str) -> tuple:
    """Check the ordinary order as well as the reversed order used during export."""
    choice = predict.load(folder, tag)
    if any(
        set(r) != {"time", "inputs", "auxiliaries", "covariates", "initial"}
        for r in requests
    ):
        raise ValueError("Unexpected prediction information")
    series = [predict.one(*choice, req) for req in requests]
    if content_hash(series) != expected:
        raise ValueError("Fresh forward replay differs from reverse issuance")
    return choice


def _parent(model: tuple, job: dict, schedule: list, curves: list) -> tuple:
    saved, item, roster, proof = model
    record = roster[item["order"][0]]
    if not job["result"]:
        if saved["primary"] is not None:
            raise ValueError("Missing selection history")
        return curves, {
            "source": record["equations"],
            "initials": record["initials"],
            "parameters": record["parameters"],
        }
    origin = predict.rule(job["prefix"], "parent")
    team, _ = predict.bind(record, origin, proof, schedule)
    forecast, _ = predict.simulate(record, team, origin, schedule, saved["scales"])
    return forecast, audit._equations(team.law, origin, schedule)


def _checks(parent: dict, result: dict, job: dict, saved: dict) -> dict:
    """Verify actual trajectories and count changes from the same starting point."""
    row = job["result"]
    if row is None:
        return {
            "outcome": job["reason"],
            "stages": {},
            "cost": [0] * 4,
            "effort": {},
            "states": None,
            "focus": None,
            "numerics": {},
        }
    stages = job["prefix"]["stages"]
    if (
        row["rule"] != saved["primary"]
        or row["graph"] != saved["graph"]
        or row["effort"] != run.budget(job["prefix"]["slots"] + row["slots"])
    ):
        raise ValueError("Changed revision, graph or budget")
    for q, z in [
        (parent, stages["parent"]["review"]["report"]),
        (result, row["report"]),
    ]:
        if (
            abs(q["nmse"] - z["nmse"]) > 1e-10
            or shapes.counts(q) != shapes.counts(z)
            or sum(p["adequate"] for p in q["contrasts"]["pairs"])
            != sum(p["adequate"] for p in z["contrasts"]["pairs"])
        ):
            raise ValueError(
                "Archived successes differ from reconstructed trajectories"
            )
    if shapes.lost(parent, result):
        raise ValueError("Previously captured feature lost")
    progression = {
        k: {"id": v["id"], "nmse": v["review"]["report"]["nmse"]}
        for k, v in stages.items()
        if k != "simple"
    }
    for k, name in [("simple", "start_"), ("final", "")]:
        progression[k] = {
            "id": row[name + "rule"]["choice"],
            "nmse": row[name + "report"]["nmse"],
        }
    return {
        "outcome": row["recovery"]["outcome"],
        "stages": progression,
        "cost": list(policy.cost(row["rule"])),
        "states": len(row["equations"]["states"]),
        "effort": row["effort"],
        "focus": row["recovery"]["focus"],
        "numerics": row["metrics"],
    }


def _case(
    public: Path,
    directory: Path,
    folder: Path,
    ref: dict,
    spec: dict,
    meta: dict,
    details: dict,
    pin: str,
    prior: tuple | None,
) -> dict:
    text, rows = release.packet(public)
    task = decode(text, rows)
    tag = spec["public"]
    requests = [inputs(r) for r in rows]
    if (
        content_hash([text, rows]) != tag
        or details["public"] != tag
        or ref["public"] != tag
        or content_hash(rows) != details["training"]
        or details["semantics"] != content_hash(task.model_dump())
    ):
        raise ValueError("Compiled inputs disagree with review or fit")
    curves = _curves(directory, spec, meta, requests)
    loaded = _predict(folder / tag, spec["selection"], requests, meta["digest"])
    saved, item, models, proof = loaded
    if (
        proof != evidence.constraints(text, rows)
        or proof["contract"] != details["graph"]
        or saved["scales"] != score._scales(rows)
    ):
        raise ValueError("Altered public evidence or training normalization")
    job_folder, key = protocol.assignment(directory, pin, ref)
    job = run.check_folder(job_folder, key, saved["revision"])
    before, initial = _parent(loaded, job, requests, curves)
    equations = job["result"]["equations"] if job["result"] else initial
    if "dynamics" in equations:
        equations = equations | {"short": readable.shorten(equations)}
    source = models[item["order"][0]]
    series = {"parent": before, "final": curves}
    if prior:
        previous, old_folder, old, oldmeta, old_public = prior
        oldtext, oldrows = release.packet(old_public)
        labels = details.get("public_names", {c.name: c.name for c in task.channels})
        _, public_rows = neutral.substitute(task, rows, labels)
        if oldrows != public_rows or content_hash([oldtext, oldrows]) != old["public"]:
            raise ValueError("Prior predictions used different training rows")
        oldchoice = sealed_read(old_folder / old["public"] / "selection.json")
        names = {labels[k]: k for k in saved["scales"]}
        if oldchoice["scales"] != {y: saved["scales"][x] for y, x in names.items()}:
            raise ValueError("Changed comparator normalization")
        earlier = _curves(previous, old, oldmeta, [inputs(r) for r in oldrows])
        series["previous"] = [{names[k]: y for k, y in e.items()} for e in earlier]
    stats = {k: observed.stats(rows, c, saved["scales"]) for k, c in series.items()}
    if abs(stats["final"]["nmse"] - meta["mean"]) > 1e-12:
        raise ValueError("Incorrect mean after replay")
    review = _checks(stats["parent"], stats["final"], job, saved)
    return locks.plain(
        {
            "name": public.name,
            "public": tag,
            "panel": panel_id(rows),
            "formal": task.model_dump(),
            "details": details,
            "selection": spec["selection"],
            "method": source["method"],
            "order": item["order"],
            "measured_starts": source["measured_starts"],
            "domains": source["domains"],
            "limitations": source["limitations"],
            "graph": saved["graph"],
            "scales": saved["scales"],
            "forecast_digest": meta["digest"],
            "curves": series,
            "stats": stats,
            "differences": {
                k: observed.compare(q, stats["final"])
                for k, q in stats.items()
                if k != "final"
            },
            "review": review,
            "equations": equations,
            "initial_model": initial,
            "probes": observed.probes(rows, curves, stats["final"], loaded),
        }
    )


def _entry(out, plan, *args):
    return locks.stage(out, "case", plan, lambda: _case(*args))


def assess(root: Path, prior: Path | None = None, workers: int = 1) -> dict:
    """Re-issue once from extracted models, cache by immutable training inputs."""
    directory = root / "run" / "connected"
    review = sealed_read(root / "review.json")
    dest = root / "assessment"
    with _lock(dest):
        current, manifest = _archive(directory, dest / "unpacked")
        parents = sealed_read(root / "run" / "source" / "parents.json")["tasks"]
        names = review["tasks"].keys()
        if names != manifest["tasks"].keys() or names != parents.keys():
            raise ValueError("Different review and sealed task rosters")
        other = None
        if prior:
            other, old = _archive(prior / "connected", dest / "previous")
            if old["tasks"].keys() != names:
                raise ValueError("Different comparator roster")
        pin = locks.pin(
            dest,
            {
                "source": review["artifact_sha256"],
                "submitted": current["artifact_sha256"],
                "previous": other["artifact_sha256"] if other else None,
            },
            {
                "audit": detached._digest(Path(__file__)),
                "symbols": detached._digest(Path(neutral.__file__)),
                "post": detached._digest(Path(observed.__file__)),
                "replay": predict.implementation(),
            },
        )
        jobs = {}
        for k in names:
            spec = manifest["tasks"][k]
            before = None
            if prior:
                before = (
                    prior / "connected",
                    dest / "previous",
                    old["tasks"][k],
                    other["tasks"][k],
                    prior / "inputs" / k,
                )
            jobs[k] = (
                dest / spec["public"],
                content_hash([pin, k]),
                root / "compiled" / k,
                directory,
                dest / "unpacked",
                parents[k],
                spec,
                current["tasks"][k],
                review["tasks"][k],
                manifest["plan"],
                before,
            )
        answers = execute(_entry, jobs, workers)
        summary = aggregate(answers)
        return sealed_write(
            dest / "summary.json",
            locks.plain(
                {
                    "plan": pin,
                    "archive": current["archive"],
                    "review": review["artifact_sha256"],
                    "cases": {k: content_hash(q) for k, q in answers.items()},
                    **summary,
                }
            ),
        )


def aggregate(answers: dict) -> dict:
    """Give each numerical panel equal weight in addition to a per-task view."""
    from collections import Counter

    batch = [answers[k] for k in sorted(answers)]
    groups = [q["panel"] for q in batch]
    scores = [{k: v["nmse"] for k, v in q["stats"].items()} for q in batch]
    refs = [k for k in scores[0] if k != "final"]
    pairs = [(k, "final") for k in refs]
    means = {
        k: observed.joint_counts([c["stats"][k] for c in batch]) for k in scores[0]
    }
    sheet = {
        "all": means,
        "grouped": results.grouped(scores, groups, pairs),
        "matched": {k: results.pairs(scores, k, "final") for k in refs},
        "outcomes": dict(Counter(q["review"]["outcome"] for q in batch)),
        "paths": dict(Counter(q["graph"]["paths"] for q in batch)),
        "conclusions": dict(
            Counter(q["graph"]["scientific_conclusion"] for q in batch)
        ),
        "terms": dict(Counter(str(q["review"]["cost"][2]) for q in batch)),
        "complexity": np.sum([q["review"]["cost"] for q in batch], axis=0).tolist(),
        "budget": dict(
            sum(
                (Counter(g) for q in batch for g in q["review"]["effort"].values()),
                Counter(),
            )
        ),
    }
    stages = [c["review"]["stages"] for c in batch if c["review"]["stages"]]
    sheet["stages"] = (
        {k: fmean(v[k]["nmse"] for v in stages) for k in stages[0]} if stages else {}
    )
    sheet["adapted"] = len(stages)
    return sheet


def read(root: Path) -> tuple[dict, dict]:
    summary = sealed_read(root / "assessment" / "summary.json")
    review = sealed_read(root / "review.json")
    if (
        review["artifact_sha256"] != summary["review"]
        or review["tasks"].keys() != summary["cases"].keys()
    ):
        raise ValueError("Changed study")
    cases = {}
    for k, digest in summary["cases"].items():
        tag = review["tasks"][k]["public"]
        record = sealed_read(root / "assessment" / tag / "case.json")
        if (
            record["plan"] != content_hash([summary["plan"], k])
            or content_hash(record["value"]) != digest
        ):
            raise ValueError("Changed case assessment")
        cases[k] = record["value"]
    return summary, cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--prior", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(assess(args.root, args.prior, args.workers)["all"]["final"])
