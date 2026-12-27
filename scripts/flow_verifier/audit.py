"""Recheck transfer identities and feedback on all original training pools."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import selection

from . import (
    controls,
    corpus,
    domains,
    engine,
    language,
    paired_controls,
    replay,
    supplement,
    transfers,
    verify,
)

OBSERVATIONS = "6798d429574621ba8f0ce17eb695da9c7aebc506d00fe6ade6e1c464ff387082"
PLAN = ids.PROJECT / "docs/PHASE_C_FLOW_PROCESS_AUDIT.md"
SIGNS = ids.PROJECT / "docs/PHASE_C_FLOW_DOMAINS.md"
FOLDER = "certified"


def method():
    return {
        "protocol": ids.sha(PLAN),
        "sign_protocol": ids.sha(SIGNS),
        "study": OBSERVATIONS,
        "source": [
            ids.sha(Path(f))
            for f in (
                __file__,
                domains.__file__,
                engine.__file__,
                transfers.__file__,
                controls.__file__,
                paired_controls.__file__,
            )
        ],
        "challenge": [controls.CONTROLS, paired_controls.SECOND],
    }


def control(t):
    kind, before = controls.predict(t)
    if kind != "exclusive_production" and kind not in language.CHAINS:
        return before
    r, q = controls.polynomial(t)
    return engine.refine(r, q, before)


def control_panel(root: Path):
    summary = {}
    for label, pin in zip(("controls", "followup"), method()["challenge"], strict=True):
        path = root / label / "controls.json"
        if ids.sha(path) != pin:
            raise ValueError("Different controls")
        cases = json.loads(path.read_bytes())["cases"]
        findings = [control(v["test"]) for v in cases]
        for finding, x in zip(findings, cases, strict=True):
            other = control(paired_controls.permuted(x["test"]))
            if finding["status"] != other["status"]:
                raise ValueError("Alias effect")
        summary[label] = [
            {"id": x["id"], "expected": x["expected"], "observed": f}
            for x, f in zip(cases, findings, strict=True)
        ]
    return summary


def evidence(row: dict, m: verify.Fit, ctx: verify.Context, mesh) -> dict:
    """Re-evaluate the graph. Preserve the independent return and formal findings."""
    if row["kind"] == "formal_paths":
        return row
    q = language.Claim(*(row[k] for k in ("kind", "source", "target", "actor", "role")))
    if q.kind == "opposing_recovery":
        if q not in ctx.steps:
            raise ValueError("Missing response")
        return row
    old = verify.positive(m, q, ctx, mesh)
    if row["evidence"] != locks.plain(old):
        raise ValueError("Cannot reproduce initial graph evidence")
    result = engine.refine(m.r, q, old)
    return verify.apply_role(q, result) | {"citation": row["citation"]}


def assess(j: corpus.Job, base: Path, calibration: dict, pool: dict, masked: bool):
    t, program, law = j.public(base)
    t, ctx = replay.armed(t, program, law, calibration, masked)
    decisions, retained, changes = [], [], {}
    if (
        program.covered != pool["complete"]
        or j.old["models"].keys() != pool["models"].keys()
    ):
        raise ValueError("Changed scope or enrollment")
    for name, r in sorted(pool["models"].items(), reverse=masked):
        old = selection.candidate(name, j.old["models"][name], "effects")
        m = replay.restore(j, base, t, name)
        groups = {
            k: [evidence(row, m, ctx, t.data.mesh) for row in r[k]]
            for k in ("checks", "optional")
        }
        hard = groups["checks"]
        c = replay.candidate(m, old, hard)
        b = replay.candidate(m, old, hard + list(old.findings[1:]))
        if r["eligible"]:
            decisions.append(c)
            retained.append(b)
        item = {
            "grade": c.grade("protected"),
            "penalties": list(c.penalties("protected")),
            "both": b.grade("protected"),
        }
        if any(item[k] != r[k] for k in item) or any(
            locks.plain(groups[k]) != r[k] for k in groups
        ):
            changes[name] = item | groups
    ranks = replay.arm_summary(decisions, program.covered)
    both = replay.arm_summary(retained, program.covered)
    for key, version in [("selection", ranks), ("both", both)]:
        supplement.unchanged(pool[key], version)
    return locks.plain({"changes": changes, "selection": ranks, "both": both})


def one(args):
    j, base, calibration, pool, folder, stamp, masked = args
    path = folder / (j.name + ".json")
    key = j.parent(stamp)

    def grade():
        return assess(j, base, calibration, pool, masked)

    if masked:
        ids.read(path, ids.content_hash({"plan": key, "value": grade()}))
    else:
        locks.stage(folder, j.name, key, grade)
    return j.name, ids.sha(path)


def run(base: Path, dest: Path, workers: int = 2, *, repeat=False):
    initial, pools, _ = supplement.load(dest, OBSERVATIONS)
    members = corpus.Inputs.load(base)
    root = dest / FOLDER
    if pools.keys() != members.jobs.keys() or workers < 1:
        raise ValueError("Invalid evaluation roster or worker count")
    with _lock(root):
        plan = method()
        stamp = ids.write(root / "method.json", plan)[ids.DIGEST]
        controls_scored = control_panel(base / corpus.READING)
        jobs = [
            (
                j,
                members.source.root,
                initial["calibration"],
                pools[key],
                root / "pools",
                stamp,
                repeat,
            )
            for key, j in sorted(members.jobs.items(), reverse=repeat)
        ]
        index = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, digest in pool.map(one, jobs):
                index[key] = digest
                print(len(index), len(jobs), key, flush=True)
        if pools.keys() != index.keys() or method() != plan:
            raise ValueError("Incomplete evaluation")
        result = ids.write(
            root / "index.json",
            {"plan": stamp, "jobs": index, "controls": controls_scored},
        )[ids.DIGEST]
        if repeat:
            ids.write(
                root / "repeat.json",
                {"index": result, "masked": True, "reversed": True},
            )
        return result


def load(dest: Path, receipt: str, *, require_repeat=True):
    info, pools, charts = supplement.load(dest, OBSERVATIONS)
    root = dest / FOLDER
    index = ids.read(root / "index.json", receipt)
    if (
        index["plan"] != ids.content_hash(method())
        or index["jobs"].keys() != pools.keys()
    ):
        raise ValueError("Wrong assessment")
    ids.read(root / "method.json", index["plan"])
    if require_repeat:
        ids.read(
            root / "repeat.json",
            ids.content_hash({"index": receipt, "masked": True, "reversed": True}),
        )
    for key, p in pools.items():
        path = root / "pools" / (key + ".json")
        if ids.sha(path) != index["jobs"][key]:
            raise ValueError("Different report")
        result = sealed_read(path)["value"]
        p["with_readout"] = p["selection"]
        for m in p["models"].values():
            m["before_audit"] = m["grade"]
        for k, item in result["changes"].items():
            p["models"][k].update(item)
        for k in ("selection", "both"):
            supplement.unchanged(p[k], result[k])
            p[k] = result[k]
    return info, pools, charts, index["controls"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--verify", dest="repeat", action="store_true")
    args = cli.parse_args()
    receipt = run(**vars(args))
    load(args.dest, receipt, require_repeat=args.repeat)
    print(receipt, flush=True)
