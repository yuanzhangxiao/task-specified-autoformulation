"""Audit all coupled choices, save every training forecast and export exact models."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen import assemble, diagnose

from . import ledger, protocol, records, replay, review, run, trial

MODULES = ("records", "ledger", "replay", "audit")
ARMS = ("parent", "A", "B", "C")


def panel_id(rows: list[dict]) -> str:
    """Match full numerical panels with the same event order and signal roles.

    Sort hashes of entire columns across all events. Sorting within each event
    could group different numerical panels inadvertently.
    """
    groups = {"time": [r["time"] for r in rows]}
    for role in ("targets", "inputs", "auxiliaries", "covariates"):
        if any(r[role].keys() != rows[0][role].keys() for r in rows):
            raise ValueError("Inconsistent numerical panel")
        groups[role] = sorted(
            content_hash([r[role][k] for r in rows]) for k in rows[0][role]
        )
    return content_hash(groups)


def _metrics(study, model, request, parts):
    """No fitting or access to future observations in either integration call."""
    item = replay.export(study.record, model, parts)
    curves = replay.predict(item, request)
    values = diagnose.arrays(curves, study.team.law.targets)
    alternative = replay.alternative(study.team.law, model, parts)
    delta = diagnose.gap(alternative, values, study.sd)
    if not np.isfinite(delta):
        raise ArithmeticError("Undefined integration gap")
    scores = study.scores(curves)
    other = diagnose._mse(alternative, study.observations, study.sd)
    return {
        "curves": curves,
        "scores": scores,
        "alternative": other,
        "delta": delta,
        "item_sha256": item["sha256"],
    }


def _replay(study, parent, arms):
    base = parent["base"]
    request = [inputs(r) for r in study.rows]
    parts = parent["grid"]["fine"]
    cache = {}
    checks = {}
    predictions = {}
    for k, choice in {"parent": base, **arms}.items():
        model, review_log = choice["model"], choice["review"]
        report = review_log["report"]
        if review_log["problems"] or review.lost(base["review"]["report"], report):
            raise ValueError("Unsafe selected model")
        if not study.team.structural(model)["support"]:
            raise ValueError("Lost dependency structure")
        stamp = content_hash(model)
        if stamp not in cache:
            cache[stamp] = _metrics(study, model, request, parts)
        verified = cache[stamp]
        scores = verified["scores"]
        values = [abs(scores[m] - report[m]) for m in ("nmse", "worst")]
        for event, v in scores["events"].items():
            for name, error in v.items():
                values.append(abs(report["events"][event][name] - error))
        for name, v in scores["per_target"].items():
            values.append(abs(report["per_target"][name] - v))
        if max(values) > 1e-11 or verified["delta"] > 1e-5:
            raise ArithmeticError(
                f"Replay disagrees for {k}, "
                f"scores {max(values)}, other method {verified['delta']}"
            )
        checks[k] = {
            "item_sha256": verified["item_sha256"],
            "model": stamp,
            "max_score_gap": max(values),
            "gap_sd": verified["delta"],
            "other_nmse": verified["alternative"],
        }
        predictions[k] = verified["curves"]
    return (
        checks,
        [
            {
                "id": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "forecast": {k: predictions[k][i] for k in ARMS},
            }
            for i, r in enumerate(study.rows)
        ],
        request,
    )


def _screen(screen):
    """Keep public numerical evidence and competition, omitting all messages."""
    return {
        k: screen.get(k)
        for k in ("costs", "activation", "operations", "bank", "combined")
    }


def _job(args):
    root, src, public, out, pin, info = args
    name, ref = info["name"], info["ref"]
    folder, key, parent, arms, contest = records.selected(root, info)
    proof = ledger.recount(folder, key, parent, arms, contest)
    record, rows, expected = assemble.load(src, public, name, ref)
    study = review.Study.make(record, rows, expected)
    work, identity = protocol.assignment(out, pin, ref)

    def take():
        checks, curves, requests = _replay(study, parent, arms)
        return {
            "training_only": True,
            "ref": ref,
            "case": name,
            "panel": panel_id(rows),
            "count": len(rows),
            "scales": study.scales,
            "targets": study.team.law.targets,
            "levels": study.team.law.levels,
            "ports": [asdict(v) for v in study.team.law.ports],
            "moved": list(study.team.law.free),
            "provider": info["receipt"],
            "screens": {
                "first": _screen(trial.source(folder, "round_one", key)),
                "final": _screen(contest),
            },
            "checks": checks,
            "promotions": proof,
            "arms": arms,
            "parent": parent,
            "record": record,
            "curves": curves,
            "requests": requests,
        }

    with _lock(work):
        table = locks.stage(work, "evidence", identity, take)
        stamp = sealed_read(work / "evidence.json")["artifact_sha256"]
    records.same(table["promotions"], proof, "Promotion mismatch")
    records.same(table["arms"], arms, "Changed forecasts")
    print(name, max(r["gap_sd"] for r in table["checks"].values()), flush=True)
    return name, {"stamp": stamp, "ref": ref, "checks": table["checks"]}


def verify(root, src, public, out, workers):
    with _lock(out):
        manifest, info = records.cases(root, src)
        code = records.sources(*MODULES)
        pin = locks.pin(out, manifest, code)
        tasks = [(root, src, public, out, pin, t) for t in info.values()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            checked = dict(pool.map(_job, tasks))
        records.same(code, records.sources(*MODULES), "Changed verification code")
        stored = sealed_write(
            out / "results.json", {"plan": pin, "source": manifest, "tasks": checked}
        )
        logs = [e for t in checked.values() for e in t["checks"].values()]
        return {
            "manifest": stored["artifact_sha256"],
            "event_count": sum(t["ref"]["count"] for t in checked.values()),
            "models_with_parent": len(logs),
            "distinct_within_variant": sum(
                len({v["model"] for v in t["checks"].values()})
                for t in checked.values()
            ),
            "max_score_gap": max(v["max_score_gap"] for v in logs),
            "max_other_method_gap_sd": max(v["gap_sd"] for v in logs),
        }


def load(out):
    manifest = sealed_read(out / "results.json")
    plan = sealed_read(out / "plan.json")
    if (
        manifest["plan"] != plan["artifact_sha256"]
        or plan["config"] != manifest["source"]
    ):
        raise ValueError("Changed verification inputs")
    records.same(records.sources(*MODULES), plan["code"], "Changed verification code")
    for name, task in manifest["tasks"].items():
        work, identity = protocol.assignment(out, manifest["plan"], task["ref"])
        item = sealed_read(work / "evidence.json")
        if (
            item["plan"] != identity
            or item["artifact_sha256"] != task["stamp"]
            or item["value"]["case"] != name
        ):
            raise ValueError("Changed evidence")
        yield item["value"]


if __name__ == "__main__":
    cli = run.options(__doc__)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(json.dumps(verify(a.root, a.source, a.public, a.out, a.workers), indent=2))
