"""Test both follow-up decisions under the earlier change of channel and event names."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import alignment, blind, continuation, joint, run, search

FOLDER = "joint_names"


def repeat(study, proof, source, previous, dest, key):
    """Start at the independently computed renamed shortlist. No comparison input."""
    translated, contract, mapping = blind.anonymize(study, proof)
    record = joint.prefix(previous["decisions"] | {"receipts": previous["receipts"]})
    anchors, chosen = continuation.pick(source, record)
    if not anchors:
        anchors = alignment._anchors(source, record)
    if anchors[-1]["id"] != chosen:
        raise ValueError("Different simplified equation")
    worker = search.Search(translated, dest, key, record["grid"])
    final, slots, recovery = joint.recover(worker, contract, anchors)
    return (
        {
            "status": "assessed",
            "grid": record["grid"],
            "stages": {"simple": anchors[-1], "final": final},
            "slots": slots,
            "recovery": recovery,
        },
        mapping,
        translated,
    )


def _original(value):
    def stage(rule, report):
        return {
            "id": rule["choice"],
            "model": rule["model"],
            "route": rule["route"],
            "review": {"report": report},
        }

    return {
        "status": "assessed",
        "grid": {"fine": value["rule"]["parts"]},
        "stages": {
            "simple": stage(value["start_rule"], value["start_report"]),
            "final": stage(value["rule"], value["report"]),
        },
        "recovery": value["recovery"],
        "slots": value["slots"],
    }


def compare(actual, study, translated, lookup, observed):
    """Check both exact parameter choices and the event identities behind the focus."""
    before = _original(actual)
    after = observed | {"grid": {"fine": observed["grid"]["fine"]}}
    result = blind.compare(before, after, lookup)
    focus = before["recovery"]["focus"]
    if result["focus"] and focus:
        emap = {
            a["trajectory_id"]: b["trajectory_id"]
            for a, b in zip(study.rows, translated.rows, strict=True)
        }
        other = observed["recovery"]["focus"]
        result["focus"] = all(emap[focus[k]] == other[k] for k in ("off", "on"))
    return result


def _job(root, public, name, ref, history, original, pin):
    _, _, proof, study = run.case(root, public, name, ref)
    label = history["tasks"][name]
    if not label["applicable"]:
        if study is not None and "receipt" not in label:
            raise ValueError("No renamed study")
        return {"applicable": False}
    source, earlier = protocol.assignment(root / "blinded", history["plan"], ref)
    first = run.check_folder(source, earlier, label["receipt"])
    folder, key = protocol.assignment(root / FOLDER, pin, ref)
    with _lock(folder):
        observed, lookup, translated = repeat(study, proof, source, first, folder, key)
        data = sealed_write(
            folder / "decision.json",
            locks.plain(
                {
                    "key": key,
                    "decisions": observed,
                    "receipts": run.receipts(folder),
                }
            ),
        )
    location, expected = protocol.assignment(root / joint.FOLDER, original["plan"], ref)
    normal = run.check_folder(location, expected, original["tasks"][name])["result"]
    checks = compare(normal, study, translated, lookup, observed)
    print("joint names", name, checks["chosen"], checks["slots"], flush=True)
    return checks | {"receipt": data["artifact_sha256"]}


def identity():
    return {
        "code": content_hash(Path(__file__).read_text()),
        "recovery": content_hash(joint.identity()),
    }


def check(root, public, workers):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    refs, ledger = run.roster(root)
    history = blind.read(root)
    joint.read(root, refs, ledger)
    original = sealed_read(root / joint.FOLDER / "manifest.json")
    cfg = {"blinded": history["artifact_sha256"], "joint": original["artifact_sha256"]}
    dest = root / FOLDER
    cold.separate(dest, [public])
    with _lock(dest):
        code = identity()
        pin = locks.pin(dest, cfg, code)
        jobs = {
            k: (root, public, k, r, history, original, pin) for k, r in refs.items()
        }
        tasks = execute(_job, jobs, workers)
        if code != identity():
            raise ValueError("Different naming check")
        return sealed_write(
            dest / "results.json", {"plan": pin, "sources": cfg, "tasks": tasks}
        )


def read(root, refs, origins):
    dest = root / FOLDER
    cfg = {"blinded": origins["rename"], "joint": origins["joint"]}
    plan = cold.check_plan(dest, cfg, identity())
    outcome = sealed_read(dest / "results.json")
    if (
        outcome["plan"] != plan
        or outcome["sources"] != cfg
        or outcome["tasks"].keys() != refs.keys()
    ):
        raise ValueError("Different comparison roster")
    for name, state in outcome["tasks"].items():
        if state["applicable"]:
            folder, key = protocol.assignment(dest, plan, refs[name])
            run.check_folder(folder, key, state["receipt"])
    return outcome


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(check(args.root, args.public, args.workers)["artifact_sha256"])
