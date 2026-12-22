"""Repeat the numerical study with blinded signal names on the same compiled graphs."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.graph_release import locks
from scripts.shape_screen import assemble

from . import protocol, records, review, run, trial


def anonymize(study: review.Study) -> review.Study:
    """Reverse lexical signal order, preserving every coordinate and dataset value."""
    fields = ("targets", "auxiliaries", "inputs", "covariates")
    original = study.team.law
    names = set(original.levels + original.targets)
    for p in original.ports:
        names.update((p.name, *p.equations))
    for k in fields:
        names.update(study.rows[0][k])
    names.update(study.record["domains"])
    mapping = {n: f"feature{i:04d}" for i, n in enumerate(sorted(names, reverse=True))}

    def translate(d):
        return {mapping[k]: v for k, v in d.items()}

    law = replace(
        original,
        levels=list(map(mapping.get, original.levels)),
        targets=list(map(mapping.get, original.targets)),
        ports=[
            replace(
                p,
                name=mapping[p.name],
                sources=tuple(mapping[n] for n in p.sources),
                equations=tuple(mapping[n] for n in p.equations),
            )
            for p in original.ports
        ],
    )
    rows = [
        {
            "time": row["time"],
            "trajectory_id": f"train_renamed_{i:04d}",
            **{k: translate(row[k]) for k in fields},
        }
        for i, row in enumerate(study.rows)
    ]
    record = {
        "domains": translate(study.record["domains"]),
        "measured_starts": [mapping[n] for n in study.record["measured_starts"]],
    }
    return replace(
        study,
        team=replace(study.team, law=law),
        rows=rows,
        record=record,
        scales=translate(study.scales),
    )


def _chosen_id(winner):
    name = winner["id"]
    if name == "origin":
        return name
    _, slot, _, index = name.split("-")
    return slot, index


def _slot(s):
    return {
        k: s[k]
        for k in (
            "slot",
            "mode",
            "term",
            "calls",
            "status",
            "derivative_replays",
            "integrations",
        )
    } | {"audits": [[x["nmse"], not x["violations"]] for x in s["audits"]]}


def repeat(
    folder: Path, key: str, study: review.Study, baseline, arms, expected, response
):
    """Only the numerical parent crosses the boundary. No new provider call."""
    blind = anonymize(study)
    grid = blind.grid()
    initial = blind.team.initial()
    check = blind.review(initial, grid)
    records.same(grid, baseline["grid"], "Changed integration rule")
    records.same(initial, baseline["base"]["model"], "Different starting parameters")
    if check["problems"]:
        raise ArithmeticError("Renamed parent failed its checks")
    origin = {"grid": grid, "base": {"id": "origin", "model": initial, "review": check}}
    # Start at the compiled model boundary. Public interpretation is out of scope.
    trial.save(folder, "origin", key, lambda: origin)
    before = protocol.prepare(blind, "", folder, key)
    records.same(before["packet"], expected["packet"], "Changed provider request")
    records.same(before["activation"], expected["activation"], "Changed activation")
    ready = before["ready"]
    controls = protocol.finish(blind, folder, key, ready)
    hybrid = protocol.finish(blind, folder, key, ready, hybrid=True, response=response)
    _, renamed, _ = protocol.models(folder, key, ready, controls, hybrid)
    results = {}
    for k, old in arms.items():
        new = renamed[k]
        results[k] = {
            "stable_selected": old["model"] == new["model"]
            and _chosen_id(old) == _chosen_id(new),
            "stable_slots": [_slot(s) for s in old["slots"]]
            == [_slot(s) for s in new["slots"]],
            "old": old["review"]["report"]["nmse"],
            "new": new["review"]["report"]["nmse"],
        }
    return results


def _job(args):
    root, src, public, out, pin, info = args
    name, ref = info["name"], info["ref"]
    _, _, parent, arms, _ = records.selected(root, info)
    folder, key = protocol.assignment(out, pin, ref)

    def redo():
        study = review.Study.make(*assemble.load(src, public, name, ref))
        return repeat(folder, key, study, parent, arms, info["ready"], info["response"])

    with _lock(folder):
        data = locks.stage(folder, "verified", key, redo)
    print(
        name,
        [
            k
            for k, v in data.items()
            if not v["stable_slots"] or not v["stable_selected"]
        ],
        flush=True,
    )
    return name, data


def verify(root, src, public, out, workers):
    with _lock(out):
        manifest, info = records.cases(root, src)
        code = records.sources("labels", "records")
        pin = locks.pin(out, manifest, code)
        tasks = [(root, src, public, out, pin, t) for t in info.values()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            table = dict(pool.map(_job, tasks))
        records.same(code, records.sources("labels", "records"), "Changed audit code")
        v = sealed_write(
            out / "results.json", {"plan": pin, "source": manifest, "table": table}
        )
        checks = [x for t in table.values() for x in t.values()]
        return {
            "hash": v["artifact_sha256"],
            "arms": len(checks),
            "max_change": max(abs(x["new"] - x["old"]) for x in checks),
            "stable_choices": sum(x["stable_selected"] for x in checks),
            "stable_slot_histories": sum(x["stable_slots"] for x in checks),
        }


if __name__ == "__main__":
    cli = run.options(__doc__)
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    print(json.dumps(verify(a.root, a.source, a.public, a.out, a.workers), indent=2))
