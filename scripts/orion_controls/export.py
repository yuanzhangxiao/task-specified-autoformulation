"""Export controls in connected format, replay sealed choices and account for work."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, protocol
from scripts.feature_revision import delivery, features
from scripts.forecast_all import score
from scripts.formal_tasks import observed
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import (
    audit,
    deliver,
    detached,
    joint_export,
    policy,
    predict,
    replication,
    run,
    shapes,
)
from scripts.shape_screen import assemble

from . import PROTOCOL, fit
from .fit import SEAL

STAGES = ("refit", "expand", "focused", "route")
COUNTS = (
    "slots",
    "attempts",
    "calls",
    "nfev",
    "audits",
    "integrations",
    "derivative_replays",
)


def _counts(slots: list[dict]) -> dict:
    """Empty nominations consume a slot, but make zero calls to the solver."""
    calls = sum(q["calls"] for q in slots)
    return {
        "slots": len(slots),
        "attempts": sum(q["calls"] > 0 for q in slots),
        "nfev": calls,
        "calls": calls,
        **{k: sum(q[k] for q in slots) for k in COUNTS[4:]},
    }


def _stages(arm: str, slots: list[dict]) -> dict:
    if arm == "extra":
        grouped = {
            k: [s for s in slots if s["mode"] == k] for k in ("refit", "term", "route")
        }
    else:
        grouped = {k: [s for s in slots if s["tag"].startswith(k)] for k in STAGES}
    if sum(map(len, grouped.values())) != len(slots):
        raise ValueError("Unclassified fit slot")
    return {k: _counts(v) for k, v in grouped.items()}


def _equation(rule: dict | None):
    """Compare the numerical object, ignoring the name of its optimizer slot."""
    return (
        None
        if rule is None
        else {k: rule[k] for k in ("model", "route", "target", "parts")}
    )


def _effort(arm: str, saved: dict, primary: dict) -> dict:
    q = saved["result"]
    slots = q["slots"]
    original = primary["result"]
    if (q["rule"] is None) != (original is None):
        raise ValueError("Adapter availability differs")
    parent, joint = None, None
    if original:
        prefix = primary["prefix"]
        parent = predict.rule({"status": "assessed", **prefix}, "parent")
        joint = original["rule"]
        if arm == "refit":
            early = [
                fit.narrow(s) for s in prefix["slots"] if s["tag"].startswith("refit")
            ]
            if early != slots[: len(early)]:
                raise ValueError(
                    "First refit opportunities differ from the frozen prefix"
                )
    rule = _equation(q["rule"])
    is_extra = arm == "extra"
    return {
        **_counts(slots),
        "by_stage": _stages(arm, slots),
        "eligible": q["eligible"],
        "changed": rule != _equation(joint if is_extra else parent),
        "changed_vs_primary": rule != _equation(joint),
        "changed_vs_parent": rule != _equation(parent),
        "status": q["status"],
        "reason": q["reason"],
        "cost": list(policy.cost(rule)) if rule else [0] * 4,
        "details": q["details"],
        "decision": saved[SEAL],
        "primary_decision": primary[SEAL],
        "slots_by_status": dict(
            Counter(s.get("status") or s.get("stop") or "unknown" for s in slots)
        ),
    }


def _check_repair(source, name, ref, folder, selected):
    """Independently bind a successful fixed-graph response on the coarser grid."""
    rule = selected["rule"]
    tag = rule["choice"].rsplit("-aligned", 1)[0]
    if tag not in ("focused0", "focused1"):
        raise ValueError("Unrecognized response repair")
    fit_row = sealed_read(folder / (tag + ".json"))["value"]
    (choice,) = (c for c in fit_row["choices"] if c["id"] == rule["choice"])
    if choice["model"] != rule["model"] or not choice["review"]["coarse_adequate"]:
        raise ValueError("Inconsistent repair checkpoint")
    focus = choice["review"]["coarse_pair"]
    record, rows, proof, study = run.case(
        source / "run", source / "compiled", name, ref
    )
    team, graph = predict.bind(record, rule, proof, [inputs(r) for r in rows])
    predictions = numeric.replay(
        team, rule["model"], selected["details"]["grid"]["check"]
    )
    report = replace(study, team=team).report(rule["model"], predictions)
    if (
        graph != selected["graph"]
        or not policy.match(selected["report"], focus)["adequate"]
        or not policy.match(report, focus)["adequate"]
    ):
        raise ValueError("Response did not reproduce on both grids")


def _bundle(source, dest, arm, name, ref, spec, parent_plan, pin, digest):
    primary, _ = fit._primary(source, ref, spec, parent_plan)
    folder, key = protocol.assignment(dest, pin, ref)
    saved = run.check_folder(folder, key, digest)
    fit.verify(arm, saved["result"])
    tag = ref["public"]
    if (
        saved["upstream"] != primary[SEAL]
        or saved["original_graph"] != primary["original_graph"]
        or saved["public"] != tag
    ):
        raise ValueError("Control using a different parent")
    if arm == "refit" and saved["result"]["reason"] == "refit_repaired":
        _check_repair(source, name, ref, folder, saved["result"])
    directory = dest / tag
    _, rows = assemble.read_public(source / "compiled" / name, tag)
    with _lock(directory):
        # Copy the original sealed fallback tree. Full model and runtime
        # validation runs through predict.load on the separate extracted copy.
        entry = delivery._materialize(
            dest, source / "run/connected", spec, saved["result"], saved[SEAL]
        )
        item = sealed_read(directory / "base/recommendation.json")
        if (
            item[SEAL] != spec["original"]
            or item["public"] != tag
            or item["order"] != spec["order"]
            or item["reviews"][item["order"][0]] != saved["original_graph"]
            or item["events"] != [row["trajectory_id"] for row in rows]
        ):
            raise ValueError("Changed construction, schedule or fallback order")
        choice = sealed_read(directory / "selection.json")
        if (
            choice[SEAL] != entry["selection"]
            or choice["revision"] != saved[SEAL]
            or choice["scales"] != score._scales(rows)
            or choice["primary"] != saved["result"]["rule"]
            or choice["graph"] != saved["result"]["graph"]
        ):
            raise ValueError("Different exported equation, graph or scales")
    return entry, _effort(arm, saved, primary)


def _replay(dest, manifest, public, workers):
    """Extract the archive and give the prediction workers input-only schedules."""
    path = dest / "MODELS.zip"
    if (dest / "verified.json").exists():
        verified = sealed_read(dest / "verified.json")
        if verified["manifest"] != manifest[SEAL] or verified[
            "archive"
        ] != detached._digest(path):
            raise ValueError("Changed verified archive")
    else:
        path = deliver.archive(dest, manifest)
    copy = dest / "unpacked"
    detached.unpack(path, copy, manifest)
    jobs = {}
    for name, spec in manifest["tasks"].items():
        tag = spec["public"]
        _, rows = assemble.read_public(public / name, tag)
        jobs[name] = (
            copy / tag,
            spec["selection"],
            [inputs(r) for r in rows],
            dest / "issued" / tag,
            manifest["plan"],
        )
    return detached._digest(path), execute(joint_export._issue, jobs, workers)


def _previous(directory: Path, tag: str, meta: dict, issued: list[dict]) -> list[dict]:
    values = [
        sealed_read(directory / "issued" / tag / f"event-{i}.json")["value"]
        for i in range(meta["events"])
    ]
    if (
        content_hash(values) != meta["digest"]
        or [q["design"] for q in values] != [q["design"] for q in issued]
        or any(q["fallback"] for q in values)
    ):
        raise ValueError("Different training schedule, primary predictions or fallback")
    return [q["predicted"] for q in values]


def _check(source, dest, name, ref, spec, effort, issued, meta):
    """Compare as issued, in common compiled target order even on uncovered models."""
    _, rows, original = assemble.load(
        source / "run/source", source / "compiled", name, ref
    )
    tag = ref["public"]
    model = sealed_read(dest / "unpacked" / tag / "selection.json")
    saved = sealed_read(dest / "runs" / tag / "decision.json")
    if (
        model[SEAL] != spec["selection"]
        or model["revision"] != saved[SEAL]
        or saved[SEAL] != effort["decision"]
    ):
        raise ValueError("Archived selection not attached to control decision")
    scales = model["scales"]
    expected = saved["result"]["report"] or audit._score(rows, original, scales)
    replay = joint_export.verify(rows, issued, expected, scales)
    prior = _previous(source / "run/connected", tag, meta, issued)
    baseline = observed.stats(rows, original, scales)
    previous = observed.stats(rows, prior, scales)
    final = observed.stats(rows, [q["predicted"] for q in issued], scales)
    if previous["nmse"] != meta["mean"] or final["nmse"] != replay["mean"]:
        raise ArithmeticError("Training replay scores differ")
    work = effort | {
        "public": tag,
        "selection": spec["selection"],
        "mean": final["nmse"],
        "vs_parent": observed.compare(baseline, final),
        "vs_primary": observed.compare(previous, final),
        "individual": shapes.counts(final),
        "complete": features.summarize(final),
    }
    summary = replay | {
        "outcome": work["reason"],
        "features": work["individual"],
        "effort": work["by_stage"],
    }
    return work, summary, final


def _inputs(dest, pin, arm, refs):
    registration = sealed_read(dest / "protocol.json")
    decisions = sealed_read(dest / "decisions.json")
    if (
        decisions["plan"] != pin
        or registration["arm"] != arm
        or registration["rules"] != PROTOCOL
        or registration["training_only"] is not True
        or decisions["protocol"] != registration[SEAL]
        or decisions["tasks"].keys() != refs.keys()
    ):
        raise ValueError("Incomplete or unregistered control")
    return decisions


def _identity() -> dict:
    return {
        "modules": {
            p.name: detached._digest(p)
            for p in (
                Path(__file__),
                Path(delivery.__file__),
                Path(observed.__file__),
                Path(features.__file__),
                Path(replication.__file__),
                Path(score.__file__),
            )
        },
        "archive": joint_export.identity(),
    }


def export(source: Path, dest: Path, arm: str, workers: int = 1) -> dict:
    if not 1 <= workers <= 5:
        raise ValueError("Choose one to five local workers")
    cold.separate(dest, [source])
    with _lock(dest):
        refs, upstream, config, code = fit.settings(source, arm)
        pin = cold.check_plan(dest, config, code)
        decisions = _inputs(dest, pin, arm, refs)
        export_plan = sealed_write(
            dest / "export-plan.json",
            {"decisions": decisions[SEAL], "implementation": _identity()},
        )
        jobs = {
            name: (
                source,
                dest,
                arm,
                name,
                ref,
                upstream["tasks"][name],
                upstream["plan"],
                pin,
                decisions["tasks"][name],
            )
            for name, ref in refs.items()
        }
        packages = execute(_bundle, jobs, workers)
        manifest = sealed_write(
            dest / "manifest.json",
            {"plan": pin, "tasks": {n: packages[n][0] for n in refs}},
        )
        archive, predictions = _replay(dest, manifest, source / "compiled", workers)
        old = sealed_read(source / "run/connected/verified.json")
        tasks, stats, reports = {}, {}, []
        for name, ref in refs.items():
            entry, check, report = _check(
                source,
                dest,
                name,
                ref,
                manifest["tasks"][name],
                packages[name][1],
                predictions[name],
                old["tasks"][name],
            )
            tasks[name], stats[name] = entry, check
            reports.append(report)
        if (
            old[SEAL] != config["source"]
            or export_plan["implementation"] != _identity()
            or _inputs(dest, pin, arm, refs) != decisions
            or (refs, upstream, config, code) != fit.settings(source, arm)
        ):
            raise ValueError("Inputs or implementation changed during export")
        effort = sealed_write(
            dest / "effort.json",
            locks.plain(
                {
                    "arm": arm,
                    "plan": pin,
                    "export": export_plan[SEAL],
                    "manifest": manifest[SEAL],
                    "archive": archive,
                    "incremental_to": "joint" if arm == "extra" else "parent",
                    "totals": {k: sum(v[k] for v in tasks.values()) for k in COUNTS},
                    "training": observed.joint_counts(reports),
                    "tasks": tasks,
                }
            ),
        )
        verified = sealed_write(
            dest / "verified.json",
            locks.plain(
                {
                    "plan": pin,
                    "manifest": manifest[SEAL],
                    "archive": archive,
                    "effort": effort[SEAL],
                    "models": len(stats),
                    "events": sum(q["events"] for q in stats.values()),
                    "mean": fmean(q["mean"] for q in stats.values()),
                    "tasks": stats,
                }
            ),
        )
        replication._collect(dest)
        return verified


if __name__ == "__main__":
    opt = fit.parser().parse_args()
    record = export(opt.source, opt.output / opt.arm, opt.arm, opt.workers)
    print({k: record[k] for k in ("models", "events", "mean", "archive")})
