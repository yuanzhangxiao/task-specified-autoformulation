"""Append one bounded, training-only decision to the sealed connected pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import orion_feature_fit
from scripts.coupled_revision import numeric, protocol, records
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import (
    alignment,
    audit,
    blind,
    connected,
    continuation,
    detached,
    predict,
    run,
    search,
    wiring,
)

from . import features, fit, rank, select

PLAN = Path("docs/PHASE_C_FEATURE_REVISION_PLAN.md")


def identity() -> dict:
    modules = [features, fit, rank, select, orion_feature_fit, blind]
    return {
        "driver": detached._digest(Path(__file__)),
        "components": {q.__name__: detached._digest(Path(q.__file__)) for q in modules},
        "connected": connected.identity(),
        "plan": detached._digest(PLAN),
    }


def inputs_for(root: Path, public: Path):
    """Read a completed parent cohort without writing anything upstream."""
    folder = root / "connected"
    refs, _, params = connected.settings(root, public)
    pin = cold.check_plan(folder, params, connected.identity())
    prior = sealed_read(folder / "manifest.json")
    verified = sealed_read(folder / "verified.json")
    if (
        pin != prior["plan"]
        or verified["manifest"] != prior["artifact_sha256"]
        or verified["plan"] != pin
        or verified["archive"] != detached._digest(folder / "MODELS.zip")
        or prior["tasks"].keys() != refs.keys()
        or verified["tasks"].keys() != refs.keys()
    ):
        raise ValueError("Unverified source of feature revisions")
    return refs, prior, verified["artifact_sha256"]


def baseline(root, public, name, ref, previous, spec):
    """Recover *all* earlier commitments, not just the final coefficient vector."""
    directory = root / "connected"
    tag = ref["public"]
    roster = sealed_read(directory / tag / "selection.json")
    folder, key = protocol.assignment(directory, previous, ref)
    saved = run.check_folder(folder, key, roster["revision"])
    if (
        spec["public"] != tag
        or saved["public"] != tag
        or spec["selection"] != roster["artifact_sha256"]
        or roster["base"] != spec["original"]
        or roster["implementation"] != predict.implementation()
    ):
        raise ValueError("Selection from a different packet")
    _, rows, proof, study = run.case(root, public, name, ref)
    value = saved["result"]
    if value is None:
        if roster["primary"] is not None:
            raise ValueError("Inconsistent fallback")
        return saved, rows, proof, None, []
    if study is None or value["rule"] != roster["primary"]:
        raise ValueError("Inconsistent combined model")
    prefix = saved["prefix"]
    anchors, chosen = continuation.pick(folder, prefix)
    if not anchors:
        anchors = alignment._anchors(folder, prefix)
    if [q["id"] for q in anchors] != value["anchors"] or anchors[-1]["id"] != chosen:
        raise ValueError("Different prior commitments")
    return saved, rows, proof, study, anchors


def _rename(rule, lookup):
    if not rule["route"]:
        return rule
    return rule | {
        "route": rule["route"] | {"driver": lookup[rule["route"]["driver"]]},
        "target": lookup[rule["target"]],
    }


def _bind(study, proof, rule):
    """Build the same inherited route even when the compiled labels are blinded."""
    team = study.team
    route = rule["route"]
    if route:
        wiring.admissible(team, study.record, proof, route, rule["target"])
        n = len(team.law.point)
        steps = rule["model"]["point"][n : n + wiring.size(route["kind"])]
        team = wiring.extend(team, [inputs(r) for r in study.rows], route, steps)
    return replace(study, team=team)


def restore(study, proof, saved, anchors, rename):
    """Use only the equation and reports available before any feature attempt."""
    current = saved["result"]
    grid = saved["prefix"]["grid"]
    rule = current["rule"]
    if rename:
        study, proof, mapping = blind.anonymize(study, proof)
        rule = _rename(rule, mapping)
        # Rebuild numerical evidence using only the renamed roles and values.
        reports = [
            study.report(m, numeric.replay(study.team, m, grid["fine"]))
            for m in (item["model"] for item in anchors)
        ]
    else:
        reports = [q["review"]["report"] for q in anchors]
    local = _bind(study, proof, rule)
    check, coarse = fit.replay(local, rule["model"], grid)
    if check["problems"] or not coarse:
        raise ArithmeticError("Original failed replay")
    report = check["report"]
    if not rename:
        records.same(report, current["report"], "Different starting forecast")
    if any(features.shapes.lost(prior, report) for prior in reports):
        raise ValueError("Earlier success missing")
    if rule["choice"] != anchors[-1]["id"]:
        reports.append(report)
    else:
        records.same(reports[-1], report, "Wrong last commitment")
    return study, local, proof, rule | {"review": check}, reports, coarse


def _inspect(study, proof, choice, refs, coarse, grid, screen, rename):
    """Validate a chosen setting again, independently of the fit callback."""
    rule = choice["rule"]
    current = _bind(study, proof, rule)
    check, other = fit.replay(current, rule["model"], grid)
    admission = features.audit(
        screen["groups"][choice["index"]], refs, check, coarse, other
    )
    if (
        admission["violations"]
        or admission["gains"] != choice["gains"]
        or check["report"]["nmse"] != choice["nmse"]
    ):
        raise ValueError("Changed feature recovery")
    payload = {"rule": rule, "report": check["report"]}
    if not rename:
        audit_result = audit._check(
            study, proof, [inputs(r) for r in study.rows], {"review": check}, rule, grid
        )
        payload.update({k: audit_result[k] for k in ("equations", "metrics", "graph")})
    return payload


def evaluate(job, proof, parent, refs, coarse, policies, compare=False):
    """Share identical fits while charging every policy for its own search."""
    scope = [parent["model"], parent["route"], content_hash(locks.plain(refs))]
    screen = job.save(
        "ranking", scope, lambda: rank.screen(job.study, proof, job.grid, parent)
    )
    groups = screen["groups"]
    slots = {}

    def get(i, mode, objective):
        name = select.tag(i, mode, objective)
        if name not in slots:
            group = groups[i]
            slots[name] = job.save(
                name,
                [scope, group],
                lambda: fit.attempt(
                    job.study,
                    job.grid,
                    parent,
                    refs,
                    coarse,
                    group,
                    mode,
                    objective,
                    name,
                ),
            )
        return slots[name]

    decisions = {k: select.decide(groups, get, refs[-1]["nmse"], k) for k in policies}
    if compare:
        # Complete the counterfactual opportunities, even when one strategy
        # stopped early. They may not influence the decisions just made.
        for i, group in enumerate(groups):
            for mode in fit.MODES:
                if mode == "refit" or mode in group:
                    get(i, mode, "shape")
        for batch in select.batches(groups, select.POLICIES[select.PRIMARY]):
            for i, mode, _ in batch:
                a, b = (get(i, mode, objective) for objective in fit.OBJECTIVES)
                if a["coords"] != b["coords"] or a["steps"] != b["steps"]:
                    raise ValueError("Different matched fit opportunities")
    return screen, slots, decisions


def task(root, public, dest, name, ref, previous, spec, pin, compare, rename):
    folder, key = protocol.assignment(dest, pin, ref)
    with _lock(folder):
        if (folder / "decision.json").is_file():
            return run.check_folder(folder, key)["artifact_sha256"]
        saved, rows, proof, study, anchors = baseline(
            root, public, name, ref, previous, spec
        )
        snapshot = {
            "key": key,
            "public": ref["public"],
            "events": len(rows),
            "source": saved["artifact_sha256"],
        }
        if study is None:
            snapshot.update(reason=saved["reason"], decisions={}, choices={})
        else:
            study, local, proof, parent, refs, coarse = restore(
                study, proof, saved, anchors, rename
            )
            grid = saved["prefix"]["grid"]
            job = search.Search(local, folder, key, grid)
            policies = list(select.POLICIES) if compare else [select.PRIMARY]
            screen, slots, decisions = evaluate(
                job, proof, parent, refs, coarse, policies, compare
            )
            selected = {
                s["rule"]["choice"]: s
                for d in decisions.values()
                if (s := d["selected"]) is not None
            }
            choices = {
                s: _inspect(study, proof, item, refs, coarse, grid, screen, rename)
                for s, item in selected.items()
            }
            snapshot.update(
                grid=grid, decisions=decisions, choices=choices, attempts=sorted(slots)
            )
        final = sealed_write(
            folder / "decision.json",
            locks.plain(snapshot | {"receipts": run.receipts(folder)}),
        )
    print("completed", name, len(snapshot["choices"]), flush=True)
    return final["artifact_sha256"]


def config(source, compare, rename):
    return {"verified": source, "compare": compare, "renamed": rename}


def run_all(root, public, dest, workers=1, *, compare=False, rename=False):
    """The only naming information passed to the worker locates immutable data."""
    if workers < 1:
        raise ValueError("Need positive worker count")
    cold.separate(dest, [root, public])
    with _lock(dest):
        refs, prior, source = inputs_for(root, public)
        code = identity()
        pin = locks.pin(dest, config(source, compare, rename), code)
        jobs = {
            name: (
                root,
                public,
                dest,
                name,
                ref,
                prior["plan"],
                prior["tasks"][name],
                pin,
                compare,
                rename,
            )
            for name, ref in refs.items()
        }
        done = execute(task, jobs, workers)
        if code != identity() or (refs, prior, source) != inputs_for(root, public):
            raise ValueError("Source changed during the experiment")
        return sealed_write(dest / "manifest.json", {"plan": pin, "tasks": done})


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Connected rehearsal")
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--rename", action="store_true")
    args = parser.parse_args()
    summary = run_all(
        args.root,
        args.public,
        args.dest,
        args.workers,
        compare=args.compare,
        rename=args.rename,
    )
    print(summary["artifact_sha256"])


if __name__ == "__main__":
    cli()
