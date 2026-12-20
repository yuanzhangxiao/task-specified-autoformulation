"""Check the complete ledger, issue every new curve and only then score."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.forecast_all import graph as domains
from scripts.graph_extrapolation.train import execute
from scripts.graph_findings import replay
from scripts.graph_panel.freeze import _independent
from scripts.graph_release import locks, release
from scripts.shape_response import landmarks, measure

from . import train
from .graph import Graph
from .solver import Solver


def _check(model, job, stamp):
    tag, kind = job
    digest = stamp["models"][tag][kind]
    if (
        content_hash(model) != digest
        or model["kind"] != kind
        or not model["training_only"]
        or model["methods"] != train.decide(model["attempts"], model["screen"])
    ):
        raise ValueError("Changed fitting decision")


def issue(g, fit, requests):
    """No future targets or metrics. Always keep a finite parent as fallback."""
    candidates = g.candidates()
    if [q.json() for q in candidates] != fit["screen"]["sites"]:
        raise ValueError("Different candidate sites")
    ids = sorted(requests)
    values = [requests[k] for k in ids]
    attempts = {k: {} for k in ids}
    for arm in sorted(set(fit["methods"].values())):
        trial = fit["attempts"][arm]
        if trial["failed"] or trial["parent"] != content_hash(g.model):
            raise ValueError("Changed endpoint")
        p = trial["point"]
        i = trial["site"]
        edits = [] if i is None else [candidates[i]]
        g.validate(p, edits)
        ref = Solver(g, values, edits, 8, False).predict(p)
        for key, x, old in zip(ids, values, ref, strict=True):
            y = g.independent(x, p, edits)
            gap = max(replay.difference(old, y, fit["scales"]).values())
            if gap > 1e-3:
                raise ArithmeticError("Replay on independent mesh disagrees")
            attempts[key][arm] = {
                "status": "forecast",
                "predicted": y,
                "gap": gap,
                "warnings": domains.domain_issues([y], fit["domains"]),
            }
    return {
        "attempts": attempts,
        "methods": fit["methods"],
        "scales": fit["scales"],
        "requests": content_hash(requests),
        "failed": [
            k for k in ("refit", "profile", "raw") if fit["methods"][k] == "parent"
        ],
    }


def _worker(out, root, job, stamp, requests, pin):
    tag, kind = job
    fit = sealed_read(root / tag / kind / "decision.json")["value"]
    _check(fit, job, stamp)
    sub = out / tag / kind
    token = content_hash([pin, job, requests])
    with _lock(sub):
        rows = locks.stage(
            sub,
            "forecasts",
            token,
            lambda: issue(Graph(kind, fit["graph"]), fit, requests),
        )
    if set(rows["attempts"]) != set(requests) or rows["requests"] != content_hash(
        requests
    ):
        raise ValueError("Incomplete forecast set")
    print("issued", tag, kind, flush=True)
    return f"{tag}/{kind}", content_hash(rows)


def _summarize(events):
    metrics = measure.summary(events)
    ref = "refit"
    for m, item in metrics.items():
        diffs = [e["scores"][m]["nmse"] - e["scores"][ref]["nmse"] for e in events]
        item["vs_refit"] = {
            "mean_difference": fmean(diffs),
            "better": sum(d < -1e-10 for d in diffs),
            "worse": sum(d > 1e-10 for d in diffs),
        }
    return metrics


def score(out, paths, stamps):
    results = []
    for p in sorted(paths):
        if not any(key.split("/")[0] == p.name for key in stamps):
            continue
        rows = release.packet(p)[1]
        labels = {r["trajectory_id"]: r for r in rows}
        support = landmarks.support(rows)
        peaks = support[0]["events"] if len(support) == 1 else {}
        for key, digest in sorted(stamps.items()):
            task, part, kind = key.split("/")
            if task != p.name:
                continue
            issued = sealed_read(out / key / "forecasts.json")["value"]
            if content_hash(issued) != digest:
                raise ValueError("Changed forecast")
            for eid, trials in sorted(issued["attempts"].items()):
                ref = issued["methods"]
                metrics = {
                    arm: measure.curves(
                        labels[eid], issued["scales"], trials[method], peaks.get(eid)
                    )
                    for arm, method in ref.items()
                }
                results.append(
                    {
                        "packet": task,
                        "fold": part,
                        "kind": kind,
                        "event": eid,
                        "scores": {"prior": metrics.pop("parent"), **metrics},
                        "used": [a for a, m in ref.items() if m != "parent"],
                        "failed": issued["failed"],
                        "methods": ref,
                        "gap": max(s["gap"] for s in trials.values()),
                    }
                )
    groups = {}
    for e in results:
        group = (
            e["packet"]
            + "/"
            + e["kind"]
            + ("/full" if e["fold"] == "full" else "/omitted")
        )
        groups.setdefault(group, []).append(e)
    if any(len({v["event"] for v in items}) != len(items) for items in groups.values()):
        raise ValueError("Overlapping omissions")
    return {
        "summaries": {k: _summarize(items) for k, items in sorted(groups.items())},
        "events": results,
        "max_gap": max(e["gap"] for e in results),
    }


def run(out, root, source, base, compact, paths, workers):
    for previous in (root, source, base, compact):
        _independent(out, previous, paths)
    pin, jobs = train.plan(root, source, base, compact, paths)
    fits = sealed_read(root / "models.json")
    if fits["plan"] != pin or set(fits["models"]) != set(jobs):
        raise ValueError("Incomplete fitting ledger")
    code = {
        "training": train.identity(),
        "scoring": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(measure.__file__),
                Path(landmarks.__file__),
                Path(roster.__file__),
            )
        },
    }
    with _lock(out):
        run_key = locks.pin(out, {"fitted": fits["artifact_sha256"]}, code)
    work = []
    for tag, _, _, requests in roster.jobs(paths):
        for kind in fits["models"].get(tag, {}):
            work.append((out, root, (tag, kind), fits, requests, run_key))
    ledger = execute(_worker, work, workers)
    if set(ledger) != {k + "/" + v for k, vs in fits["models"].items() for v in vs}:
        raise ValueError("Missing predictions")
    with _lock(out):
        done = sealed_write(out / "issued.json", {"plan": run_key, "issued": ledger})
        report = score(out, paths, ledger)
        return sealed_write(
            out / "scores.json", {"issued": done["artifact_sha256"], **report}
        )


if __name__ == "__main__":
    cli = train.parser()
    cli.add_argument("--out", type=Path, required=True)
    print(run(**vars(cli.parse_args()))["artifact_sha256"])
