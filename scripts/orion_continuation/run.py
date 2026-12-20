"""Reconstruct both sets of cold training decisions, then lock the continuation."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_extrapolation import train
from scripts.graph_release import locks
from scripts.orion_grouped import choice, cold
from scripts.orion_grouped import panel as strict
from scripts.orion_nested import model, panel, scratch

from . import fit


def identity():
    return {
        "data": strict.identity(),
        "solver": fit.identity(),
        "training": content_hash(Path(__file__).read_text()),
    }


def _entry(text, rows, selected, design, fits):
    scope, _ = cold.scope(text, rows)
    if (
        "design" not in scope
        or scope["design"] != design
        or selected["training"] != content_hash(rows)
        or selected.get("fallback")
    ):
        raise ValueError("Unverified prior nested assignment")
    family = selected["choices"]["nested"]
    if family not in cold.KINDS:
        raise ValueError("Missing qualifying parent")
    return {
        "rows": rows,
        "family": family,
        "parent": selected["models"][family],
        "starts": [fits[key][family]["model"] for key in design["problems"]],
    }


def event_sources(source, paths, outer):
    """Verify original fit and eligibility without loading issued curves or scores."""
    panel_root = source / "panel"
    cfg, stamp, fits = panel._cold(source / "cold", paths)
    pin = cold.check_plan(
        panel_root, {"inner": stamp, "policy": scratch.POLICY}, model.identity()
    )
    ledger = panel._ledger(panel_root, paths, cfg, fits, pin, False)
    saved = panel._selection(panel_root, paths, outer, cfg, ledger, False)
    work = {}
    for p in paths:
        for part, job in cfg["public"][p.name].items():
            text, rows = parents.complement(p, job)
            item = saved["records"][p.name][part]
            work[p.name + "/" + part] = _entry(
                text, rows, item, cfg["designs"][p.name][part], fits
            )
    return saved["artifact_sha256"], work


def group_sources(source, parent, supplement, paths):
    """Check the segment and whole-event routes on the original public roster."""
    panel_root = source / "panel"
    schema, work = cold.config(parent, paths)
    complete, fits = choice.inner(source / "cold", schema, work)
    pin = cold.check_plan(
        panel_root, {"cold": complete, "scopes": schema["scopes"]}, strict.identity()
    )
    plans = sealed_read(parent / "plan.json")["config"]["tasks"]
    jobs = [
        (tag, p, job, schema["scopes"][tag])
        for tag, p, job in train.cases(paths, plans)
        if "excluded" not in schema["scopes"][tag]
    ]
    ledger = strict._ledger(panel_root, jobs, fits, pin, False)
    saved = strict._selection(
        panel_root, parent, supplement, paths, schema, plans, jobs, ledger, False
    )
    result = {}
    for tag, p, job, scope in jobs:
        text, rows = train.complement(p, job)
        result[tag] = _entry(text, rows, saved["records"][tag], scope["design"], fits)
    return saved["artifact_sha256"], result


def config(a):
    """Only identical parents, inner models, and training events may share a fit."""
    group, group_work = group_sources(a.grouped, a.parent, a.supplement, a.public)
    matched = {tag.split("/")[0] for tag in group_work}
    paths = [p for p in a.public if p.name in matched]
    assignment, event_work = event_sources(a.nested, paths, {"v3": a.v3, "v4": a.v4})
    tasks = {}
    index = {}
    for mode, items in (("event", event_work), ("command", group_work)):
        index[mode] = {}
        for tag, task in items.items():
            key = content_hash(task)
            if key in tasks and tasks[key] != task:
                raise ValueError("Conflicting task identity")
            tasks[key] = task
            index[mode][tag] = key
    if not tasks:
        raise ValueError("No eligible paired tasks")
    return {
        "choices": {"command": group, "event": assignment},
        "policy": fit.POLICY,
        "index": index,
    }, tasks


def _worker(root, key, task):
    if content_hash(task) != key:
        raise ValueError("Different fitting task")
    start = perf_counter()
    result = fit.fit(**task, checkpoint=root / key)
    print(
        key[:10],
        task["family"],
        result["evaluations"],
        round(perf_counter() - start, 2),
        flush=True,
    )
    return key, result["artifact_sha256"]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "nested", "grouped", "v3", "v4", "parent", "supplement"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2), default=1)
    p.add_argument("public", nargs="+", type=Path)
    return p


def separate(a):
    cold.separate(
        a.root, [a.nested, a.grouped, a.v3, a.v4, a.parent, a.supplement, *a.public]
    )


def run(a):
    separate(a)
    with _lock(a.root):
        code = identity()
        schema, tasks = config(a)
        stamp = locks.pin(a.root, schema, code)
        print("plan", stamp, "distinct assignments", len(tasks), flush=True)
        jobs = [(a.root / "fits", k, v) for k, v in sorted(tasks.items())]
        records = train.execute(_worker, jobs, a.workers)
        if identity() != code:
            raise ValueError("Changed implementation")
        return sealed_write(
            a.root / "decisions.json", {"plan": stamp, "records": records}
        )


if __name__ == "__main__":
    print("sealed", run(parser().parse_args())["artifact_sha256"])
