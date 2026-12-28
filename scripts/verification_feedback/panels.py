"""Extract public training cohorts and commit the parent challenges before fitting."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import partial
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import graph
from scripts.flow_verifier import audit, corpus, display, engine, public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import training

from . import decisions, evidence

PANELS = ("current", "joint", "small")
PLAN = ids.PROJECT / "docs/PHASE_C_VERIFICATION_FEEDBACK_PLAN.md"
REFERENCE = "flow-verifier-20261227"


def method() -> dict:
    return {
        "registration": ids.sha(PLAN),
        "data": display.ASSESSMENT,
        "reading": corpus.SUPPLIED,
        "interface": public.implementation(),
        "code": {
            Path(k).name: ids.sha(Path(k))
            for k in [__file__, decisions.__file__, evidence.__file__]
        },
    }


def intake(base: Path, packet: dict, mask=False):
    folder = base / corpus.PREVIOUS / "packets" / packet["token"]
    if (
        folder.name != packet["token"]
        or {p.name: ids.sha(p) for p in folder.iterdir()} != packet["files"]
    ):
        raise ValueError("Changed public split")
    t = training.receive(folder)
    if t.noisy or not t.measured.all():
        raise ValueError("This experiment requires dense, noiseless training")
    law = read_seal(folder / "observation.json")
    ctx = engine.context(t, packet["reading"], law)
    if mask:
        from scripts.flow_verifier import replay

        t, ctx = replay.armed(
            t, ctx.program, law, {"level_q": 0.0, "pair_q": ctx.pair_cutoff}, True
        )
        t = training.Training.prepare(t.brief, t.rows)
    return t, ctx


def missing_routes(rows: dict, keys: dict) -> list[str]:
    family = defaultdict(list)
    for k, v in keys.items():
        if any(
            c["role"] == "required"
            and c.get("basis") == "no_ordered_route"
            and c["status"] == "conflict"
            for c in rows[k]["checks"]
        ):
            family[v].append(k)
    return sorted(min(g, key=lambda k: (rows[k]["loss"], k)) for g in family.values())


def starters(panel, rows: dict, keys: dict, primary: str):
    jobs = decisions.launches(rows, primary, set(keys), challenge=panel != "current")
    if panel == "joint":
        for k in missing_routes(rows, keys):
            jobs.setdefault(k, []).append("route")
    return jobs


def snapshot(job, pool: dict, panel: str, t, ctx) -> dict:
    rows = {
        k: {
            field: r[field] for field in ("loss", "cost", "checks", "grade", "optional")
        }
        for k, r in pool["models"].items()
        if r["eligible"]
        and not (panel == "joint" and k.startswith(("extend-", "refit-")))
    }
    original = decisions.select(rows, ctx.program.covered)
    if panel != "joint" and original["complete"] != pool["selection"]["complete"]:
        raise ValueError("Inconsistent previous selection")
    fits = {k: public.fitted(job.fits[k]) for k in rows if k in job.fits}
    public.check(
        {
            "version": 1,
            "packet": job.token,
            "reading": job.spec,
            "limits": [],
            "trials": fits,
        },
        job.token,
    )
    if rows.keys() - fits.keys() - {"parent"}:
        raise ValueError("Missing previous model")
    shape = {
        k: graph.restore(t.brief, item["option"]["model"]).key
        for k, item in fits.items()
        if "model" in item["option"]
    }
    primary = original["complete"]["primary"]["key"]
    jobs = starters(panel, rows, shape, primary)
    replayed = {primary, *jobs}
    replayed.update(
        k
        for k, r in rows.items()
        if any(decisions.precision_actors(f) for f in r["checks"])
    )
    for k in sorted(replayed):
        if k not in fits:
            raise ValueError("Uneditable forecast requires a typed fit")
        assessment = evidence.evaluate(t, ctx, fits[k])
        evidence.confirm(assessment, rows[k])
        rows[k] = assessment
    refined = decisions.select(rows, ctx.program.covered)
    if refined["complete"]["primary"]["key"] != primary:
        raise ValueError("A fixed-point recheck changed the launch parent")
    return {
        "token": job.token,
        "files": job.files,
        "reading": job.spec,
        "panel": panel,
        "code": job.code,
        "covered": ctx.program.covered,
        "original": original,
        "refined": refined,
        "keys": shape,
        "selection": primary,
        "rows": rows,
        "fits": fits,
        "jobs": jobs,
        "checked": sorted(replayed),
    }


def enroll(base: Path, dest: Path):
    _, pools, _, _ = audit.load(base / REFERENCE, display.ASSESSMENT)
    source = corpus.Inputs.load(base)
    plan = ids.write(dest / "plan.json", method())[ids.DIGEST]
    roster = {}
    for job in sorted(source.jobs.values(), key=lambda j: j.token):
        if job.panel != "archive":
            continue
        for panel in PANELS:
            j = source.jobs["conditions_" + job.token] if panel == "small" else job
            if j.code != job.code or j.spec != job.spec or j.files != job.files:
                raise ValueError("Unmatched public task")
            p = {"token": j.token, "files": j.files, "reading": j.spec}
            t, ctx = intake(base, p)
            key = panel + "/" + job.token
            parent = ids.content_hash([plan, p, panel, j.parent(plan)])
            entry = locks.stage(
                dest, key, parent, partial(snapshot, j, pools[j.name], panel, t, ctx)
            )
            record = dest / (key + ".json")
            roster[key] = {
                "digest": ids.sha(record),
                "plan": parent,
                "jobs": entry["jobs"],
                "selection": entry["selection"],
                "code": job.code,
            }
            print(
                key, len(entry["rows"]), entry["selection"], entry["jobs"], flush=True
            )
    if len(roster) != len(PANELS) * 9 or ids.content_hash(method()) != plan:
        raise ValueError("Incomplete or changing enrollment")
    return ids.write(dest / "index.json", {"plan": plan, "pools": roster})[ids.DIGEST]


def roster(dest: Path, receipt: str) -> dict:
    index = ids.read(dest / "index.json", receipt)
    if ids.content_hash(method()) != index["plan"]:
        raise ValueError("Changed enrollment method")
    ids.read(dest / "plan.json", index["plan"])
    return index["pools"]


def read(dest: Path, key: str, info: dict):
    file = dest / (key + ".json")
    if ids.sha(file) != info["digest"]:
        raise ValueError("Changed enrolled inputs")
    item = locks.stage(dest, key, info["plan"], lambda: None)
    if item["jobs"] != info["jobs"] or key != item["panel"] + "/" + item["token"]:
        raise ValueError("Wrong task or invitations")
    return item


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    root = args.dest / "enroll"
    with _lock(root):
        print(enroll(args.base, root))
