"""Authenticate prior fitting choices and solve both nested graphs before prediction."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_choice import commands
from scripts.graph_extrapolation import train
from scripts.graph_release import locks, release
from scripts.orion_grouped import choice, cold
from scripts.orion_nested import model as nested

from . import model, review


def identity():
    return {
        "solver": model.identity(),
        "nested": nested.identity(),
        "intervals": commands.identity(),
        "script": content_hash(Path(__file__).read_text()),
        "choice": content_hash(Path(choice.__file__).read_text()),
    }


def _source(a, key, rows, text, mode):
    """Replay the selector solely from its fitting ledger and intact parent fits."""
    path = a.public
    scope, _ = cold.scope(text, rows)
    if "design" not in scope:
        raise ValueError("No nested training evidence")
    tag = path.name + "/" + key
    if mode == "event":
        paths = {"v3": a.v3 / tag / "fits", "v4": a.v4 / tag / "fits"}
        source = a.nested
    else:
        source = a.grouped
        if scope["mode"] == "segment":
            paths = {f: a.supplement / tag / k for f, k in cold.KINDS.items()}
        else:
            paths = {
                "v3": a.parent / tag / "panel/oscillator",
                "v4": a.parent / tag / "selection/cycle",
            }
    panel = source / "panel"
    ledger = sealed_read(panel / "inner.json")
    earlier = sealed_read(panel / "decisions.json")
    if earlier["inner"] != ledger["artifact_sha256"]:
        raise ValueError("Changed inner selections")
    forecasts = ledger["predictions"]
    fits = {f: cold.read(p, rows, f) for f, p in paths.items()}
    if mode == "event":
        preds = forecasts[path.name][key]
        decision = nested.decide(rows, scope["design"], preds, fits)
        old = earlier["records"][path.name][key]
        stamp = content_hash([ledger["plan"], path.name, key, scope["design"]])
    else:
        preds = forecasts[tag]
        decision = choice.decide(rows, scope, preds, fits)
        old = earlier["records"][tag]
        stamp = content_hash([ledger["plan"], tag, scope["design"]])
    inner = sealed_read(panel / tag / "inner.json")
    if decision != old or inner["value"] != preds or inner["plan"] != stamp:
        raise ValueError("Prior family or evidence differs")
    selected = decision["choices"]["nested"]
    return (selected, paths[selected]), content_hash(decision)


def roster(a):
    """Only the specified training packet and the independent synthetic control."""
    cold.separate(
        a.root,
        [
            a.public,
            a.nested,
            a.grouped,
            a.parent,
            a.supplement,
            a.v3,
            a.v4,
            a.synthetic,
            a.interval,
        ],
    )
    case = a.public.name
    conventional = parents.manifest([a.public])[case]
    saved = sealed_read(a.nested / "cold/plan.json")["config"]["public"][case]
    if saved != conventional:
        raise ValueError("Different conventional omissions")
    strict = sealed_read(a.parent / "plan.json")["config"]
    plan = strict["tasks"][case]
    text, rows = release.packet(a.public)
    drivers = [{k: r[k] for k in ("time", "inputs", "trajectory_id")} for r in rows]
    groups = train.groups.group(drivers, strict["count"])
    if (
        locks.plain(groups) != plan["design"]
        or [j["omit"] for j in plan["parts"].values()] != groups["folds"]
    ):
        raise ValueError("Different held command histories")
    jobs = {}
    for mode, spec in (("event", saved), ("group", plan["parts"])):
        method = parents.complement if mode == "event" else train.complement
        for key, job in spec.items():
            text, rows = method(a.public, job)
            prior, parent = _source(a, key, rows, text, mode)
            jobs[mode + "/" + key] = (text, rows, prior, parent, job["omit"])
    text, rows = release.packet(a.synthetic)
    fits = {k: cold.read(a.interval / k, rows, k) for k in cold.KINDS}
    saved = sealed_read(a.interval / "decision.json")["choice"]
    models = {f: r["model"] for f, r in fits.items()}
    family = commands.rank(models, None)["use"]
    if saved["use"] != family or saved["models"] != models:
        raise ValueError("Changed synthetic choice")
    jobs["synthetic"] = (
        text,
        rows,
        (family, a.interval / family),
        content_hash(saved),
        [],
    )
    return jobs


def config(jobs):
    return {
        "policy": review.POLICY,
        "jobs": {
            tag: {
                "public": content_hash([p, rows]),
                "family": prior[0],
                "parent": decision,
                "omit": omit,
            }
            for tag, (p, rows, prior, decision, omit) in jobs.items()
        },
    }


def _worker(root, tag, text, rows, prior):
    start = perf_counter()
    saved = model.fit(text, rows, checkpoint=root / tag, prior=prior)
    if "abstain" in saved:
        print(tag, saved["abstain"], flush=True)
    else:
        print(
            tag,
            saved["family"],
            saved["slots"]["automatic"],
            saved["rejections"],
            [t["optimizer"]["evaluations"] for t in saved["trials"].values()],
            round(perf_counter() - start, 2),
            flush=True,
        )
    return tag, saved["artifact_sha256"]


def run(a):
    jobs = roster(a)
    with _lock(a.root):
        code = identity()
        stamp = locks.pin(a.root, config(jobs), code)
        print("locked", stamp, len(jobs), flush=True)
        work = [
            (a.root / "fits", tag, t, r, p) for tag, (t, r, p, _, _) in jobs.items()
        ]
        receipts = train.execute(_worker, work, a.workers)
        if code != identity():
            raise ValueError("Changed solver")
        return sealed_write(
            a.root / "decisions.json", {"plan": stamp, "records": receipts}
        )


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in (
        "root",
        "public",
        "nested",
        "grouped",
        "v3",
        "v4",
        "parent",
        "supplement",
        "synthetic",
        "interval",
    ):
        cli.add_argument("--" + field, required=True, type=Path)
    cli.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    return cli


if __name__ == "__main__":
    print("complete", run(parser().parse_args())["artifact_sha256"])
