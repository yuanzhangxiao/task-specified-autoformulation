"""Predict from frozen decisions, then assess complete features on training events."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import audit as panels
from scripts.coupled_revision import records
from scripts.cross_response import parents
from scripts.forecast_all import score
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import audit, detached, joint_export, predict, shapes
from scripts.shape_screen import assemble

from . import cohort, depth, features, folds, select, turns

BEFORE = "incumbent"
POLICIES = (*select.POLICIES, depth.SUPPORTED, depth.SECOND)


def identity():
    return {
        "revision": detached._digest(Path(__file__)),
        "extension": depth.identity(),
        "dependencies": {
            k.__name__: detached._digest(Path(k.__file__))
            for k in (cohort, folds, parents, panels, score, shapes, features, turns)
        },
        "replay": predict.implementation(),
        "scoring": audit.identity(),
    }


def arms(decision: dict):
    """Only distinct choices require integration. Every arm has a fixed fallback."""
    return {BEFORE: BEFORE} | {
        k: picked["rule"]["choice"]
        if (picked := decision["decisions"].get(k, {}).get("selected"))
        else BEFORE
        for k in POLICIES
    }


def settings(decision: dict):
    return {
        key: {"primary": entry["rule"], "graph": entry["graph"]}
        for key, entry in decision["choices"].items()
    }


def _issue(directory, expected, chosen, schedules, out, pin):
    """This worker's only inputs are frozen models, schedules, and measured starts."""
    saved, item, pool, proof = predict.load(directory, expected)
    if any(
        set(s) != {"initial", "time", "inputs", "auxiliaries", "covariates"}
        for s in schedules
    ):
        raise ValueError("Prediction requires an input-only schedule")
    results = {}
    with _lock(out):
        for ident, fields in {BEFORE: {}, **chosen}.items():
            cfg = saved | fields
            batch = []
            for j, event in enumerate(schedules):

                def forecast(e=event, c=cfg):
                    try:
                        return predict.one(c, item, pool, proof, e)
                    except ValueError as exc:
                        if "No numerical trajectory" not in str(exc):
                            raise
                        return {"design": content_hash(e), "unavailable": str(exc)}

                given = locks.stage(
                    out,
                    content_hash([ident, j]),
                    content_hash([pin, expected, fields, event]),
                    forecast,
                )
                if given["design"] != content_hash(event):
                    raise ValueError("Mismatched event")
                batch.append(given)
            results[ident] = batch
    return results


def assess(rows: list[dict], batch: list[dict], scales: dict, targets: list) -> dict:
    """Fit-complement scaling throughout. A failure has no fabricated numeric score."""
    if set(targets) != set(scales) or len(targets) != len(scales):
        raise ValueError("Incorrect target dimensions")
    available, curves, tests, failed, fallback = [], [], [], [], []
    for i, (r, answer) in enumerate(zip(rows, batch, strict=True)):
        if answer["design"] != content_hash(inputs(r)):
            raise ValueError("Score and prediction used inconsistent inputs")
        if answer.get("unavailable"):
            failed.append(i)
            continue
        if answer["fallback"]:
            fallback.append(i)
        y = answer["predicted"]
        available.append(r)
        curves.append(y)
        for j, col in enumerate(targets):
            checks = shapes.trace(r["time"], r["targets"][col], y[col], scales[col])
            other = turns.inspect(
                r["time"], r["targets"][col], y[col], scales[col], checks
            )
            tests.append({"row": i, "output": j, "tests": checks, "patterns": other})
    metrics = audit._score(available, curves, scales) if curves else {"nmse": None}
    return metrics | {
        "shapes": tests,
        "failed": failed,
        "fallback": fallback,
        "attempts": len(rows),
        "predicted": len(available),
        "digest": content_hash(batch),
    }


def _annotate(before, after):
    """Retain identities to distinguish losses from gains even at identical totals."""
    if before["failed"] != after["failed"]:
        return {"status": "different_coverage"}
    shapes.lost(before, after)
    a, b = features._passed(before)
    x, y = features._passed(after)
    m, n = (turns.complete(q, any_predecessor=True) for q in (before, after))
    return {
        "status": "matched",
        "gained": sorted(x - a),
        "lost": sorted(a - x),
        "individual": [len(y - b), len(b - y)],
        "any_gained": sorted(n - m),
        "any_lost": sorted(m - n),
    }


def _plan(root, public, dest, omitted):
    """Read every decision before producing a single forecast of omitted data."""
    if not omitted:
        return {"full": cohort.read(root, public, dest / "full")}, None
    base = dest / "splits"
    panels_by_fold = {
        f: cohort.read(base / f, base / f / "inputs", dest / f) for f in folds.FOLDS
    }
    partition = sealed_read(base / "partition.json")
    expected = parents.manifest(sorted(d for d in public.iterdir() if d.is_dir()))
    if partition["tasks"] != expected:
        raise ValueError("Different omission plan")
    for fold, panel in panels_by_fold.items():
        if panel.refs.keys() != expected.keys() or any(
            ref["public"] != expected[name][fold]["public"]
            for name, ref in panel.refs.items()
        ):
            raise ValueError("Omitted data entered construction")
    return panels_by_fold, partition


def _omitted(all_rows, used, omit):
    ids = [r["trajectory_id"] for r in all_rows]
    if (
        len(set(ids)) != len(ids)
        or len(set(omit)) != len(omit)
        or not set(omit) <= set(ids)
    ):
        raise ValueError("Invalid omissions")
    if used != [r for r in all_rows if r["trajectory_id"] not in omit]:
        raise ValueError("Omitted event in fit or different training data")
    return [r for r in all_rows if r["trajectory_id"] in omit]


def evaluate(root: Path, public: Path, dest: Path, omitted: bool, workers: int):
    """Write new receipts separately from all fitting and selection artifacts."""
    roster, partition = _plan(root, public, dest, omitted)
    # Every fit uses the physically isolated subset in its Panel. Complete and
    # seal every decision before making the first omitted forecast.
    extra = {
        f: depth.extend(panel, dest / "depth" / f, workers)
        for f, panel in roster.items()
    }
    refs = assemble.index(root / "source")["tasks"]
    cohort.validate_packets(public, refs)
    where = dest / ("omitted" if omitted else "fitted")
    cold.separate(where, [root, public])
    cfg = {
        "all_inputs": {k: v["public"] for k, v in refs.items()},
        "partition": partition["artifact_sha256"] if omitted else None,
        "selections": {f: p.ledger["artifact_sha256"] for f, p in roster.items()},
        "depth": {f: e["artifact_sha256"] for f, e in extra.items()},
    }
    with _lock(where):
        code = identity()
        pin = locks.pin(where, cfg, code)
        jobs, summaries, frozen = {}, {}, {}
        for f, panel in roster.items():
            for name, ref in panel.refs.items():
                parent, decision, _, _ = cohort.case(panel, name)
                supplement = depth.read(panel, dest / "depth" / f, extra[f], name)
                decision = depth.attach(decision, supplement)
                if not omitted:
                    frozen[f, name] = parent, decision
                spec = panel.prior["tasks"][name]
                source = panel.root / "connected" / spec["public"]
                selection = sealed_read(source / "selection.json")
                if selection["artifact_sha256"] != spec["selection"]:
                    raise ValueError("Different fitted scales")
                scales = selection["scales"]
                _, all_rows = assemble.read_public(public / name, refs[name]["public"])
                _, used = assemble.read_public(panel.public / name, ref["public"])
                records.same(scales, score._scales(used), "Wrong normalization")
                if omitted:
                    omit = partition["tasks"][name][f]["omit"]
                    rows = _omitted(all_rows, used, omit)
                else:
                    rows = used
                if parent:
                    # Recover the coordinate order of the model, not JSON key order.
                    _, _, _, study = cohort.run.case(
                        panel.root, panel.public, name, ref
                    )
                    targets = study.team.law.targets
                else:
                    targets = list(scales)
                jobs[f, name] = (
                    source,
                    spec["selection"],
                    settings(decision),
                    [inputs(r) for r in rows],
                    where / "issued" / f / ref["public"],
                    pin,
                )
                summaries[f, name] = {
                    "group": panels.panel_id(all_rows),
                    "arms": arms(decision),
                    "targets": targets,
                    "scales": scales,
                    "rows": [r["trajectory_id"] for r in rows],
                    "public": ref["public"],
                    "decision": decision["artifact_sha256"],
                }
        forecasts = execute(_issue, jobs, workers)
        answers = {f: {} for f in roster}
        for (f, name), m in summaries.items():
            _, samples = assemble.read_public(public / name, refs[name]["public"])
            rows = [r for r in samples if r["trajectory_id"] in m["rows"]]
            if [r["trajectory_id"] for r in rows] != m["rows"]:
                raise ValueError("Changed evaluation order")
            results = {}
            if not omitted:
                parent, decision = frozen[f, name]
            for key, batch in forecasts[f, name].items():
                r = assess(rows, batch, m["scales"], m["targets"])
                if not omitted and parent:
                    original = parent if key == BEFORE else decision["choices"][key]
                    report = original["report"]
                    joint_export.verify(rows, batch, report, m["scales"])
                    if shapes.lost(r, report) or shapes.lost(report, r):
                        raise ValueError("Detached feature verdict changed")
                results[key] = r
            for result in results.values():
                result["paired"] = _annotate(results[BEFORE], result)
            record = sealed_write(
                where / f / m["public"] / "scores.json",
                locks.plain({"plan": pin, **m, "scores": results}),
            )
            answers[f][name] = record["artifact_sha256"]
        if code != identity():
            raise ValueError("Assessment changed during replay")
        return sealed_write(
            where / "verified.json", {"plan": pin, "inputs": cfg, "tasks": answers}
        )


def read(where: Path):
    """Verify every score sheet is present, including unchanged recommendations."""
    v = sealed_read(where / "verified.json")
    ledger = v["inputs"]
    if cold.check_plan(where, ledger, identity()) != v["plan"]:
        raise ValueError("Different scoring program")
    if v["tasks"].keys() != ledger["selections"].keys():
        raise ValueError("Missing fold")
    found = {}
    for f, tasks in v["tasks"].items():
        if tasks.keys() != ledger["all_inputs"].keys():
            raise ValueError("Incomplete panel")
        paths = list((where / f).glob("*/scores.json"))
        by_id = {p.parent.name: sealed_read(p) for p in paths}
        inventory = {r["artifact_sha256"]: tag for tag, r in by_id.items()}
        if len(paths) != len(tasks) or set(inventory) != set(tasks.values()):
            raise ValueError("Changed score sheet")
        for name, digest in tasks.items():
            data = by_id[inventory[digest]]
            if data["plan"] != v["plan"] or data["public"] != inventory[digest]:
                raise ValueError("Unbound evaluation")
            found[f, name] = data
    return v, found


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("root", "public", "dest"):
        cli.add_argument("--" + argument, type=Path, required=True)
    cli.add_argument("--omitted", action="store_true")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = evaluate(args.root, args.public, args.dest, args.omitted, args.workers)
    print(result["artifact_sha256"], "verified", len(result["tasks"]), "folds")
