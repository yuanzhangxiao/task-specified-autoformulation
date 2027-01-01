"""Observe the reference through its checked training receipts with no intervention."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.integration_audit import effort, supports
from scripts.integration_audit import training as prior
from scripts.robust_transfer import backup, study

from . import archive, evidence

PLAN = ids.PROJECT / "docs/PHASE_C_INTEGRATED_REVISION_PLAN.md"
PIN = "853ba47e6a0dab28d932b558f20b9f49e3db51940722545ecb6638f63f1488ce"


def sources() -> dict:
    """Limit the passive identity to its own sources and inherited engines."""
    if ids.sha(PLAN) != PIN:
        raise ValueError("Changed registration")
    return {
        "plan": PIN,
        "old": p.digest(study.version()),
        "sources": {
            module.__name__: ids.sha(Path(module.__file__))
            for module in (
                evidence,
                archive,
                prior,
                effort,
                archive.panel,
                supports,
                supports.old,
                supports.proof,
            )
        },
        "driver": ids.sha(Path(__file__)),
    }


def record(a: archive.Archived, visit: evidence.Evidence):
    b = a.before
    stages = {}
    for key in ("initial", a.base["primary"]):
        if key:
            old = a.base["strategies"][key]
            item = old["selected"][old["forecast"]]["fit"]
            label = "initial" if key == "initial" else "revised"
            stages[label] = visit.bound(item["option"] | {"result": item["result"]})
    for k, point in (
        ("library", a.library["selected"]),
        ("routed", b.point),
        ("reference", a.reference["selected"]),
    ):
        stages[k] = visit.bound(point)
    return {
        "evidence": visit.describe(),
        "stages": stages,
        "last": a.reference["primary"],
        "fallback": backup.verify(a.reference),
        "attempts": a.final["panel"]["arms"].get("compact"),
    }


def _one(args):
    sequence, dest, plan, verify = args
    s = sequence
    path = dest / "cases" / (s.name + ".json")
    tag = {"plan": plan, "job": s.name, "pins": p.digest(s.pins)}
    if path.exists() and not verify:
        old = p.load(path)
        if any(old[k] != v for k, v in tag.items()):
            raise ValueError("Mismatched cached decision")
        return s.name, p.digest(old)
    a = archive.current(s)
    ev = evidence.Evidence(a.before.problem.data)
    data = record(a, ev)
    policy = archive.replay(a, s)
    if data != record(a, ev) or policy["primary"] != data["last"]:
        raise ArithmeticError("Changed decision under observation")
    trials = list(effort.evidence(s.base / "frozen/initial/receipts", a.before.pool))
    data["paired_starts"] = effort.tally(trials)
    data["unchanged"] = True
    data["archive_checked"] = len(a.final["archive"])
    receipt = locks.plain(tag | {"result": data})
    return s.name, p.save(path, receipt, verify=verify)


def run(public, base, routed, primary, pin, root, workers=1, *, verify=False):
    if not 1 <= workers <= 8 or any(
        root.resolve().is_relative_to(d.resolve()) or root.is_symlink()
        for d in (public, base, routed, primary)
    ):
        raise ValueError("Choose a separate work directory and a bounded worker count")
    jobs = archive.assignments(public, base, routed, primary, pin)
    code = sources()
    plan = p.save(root / "plan.json", {"method": code, "training": pin}, verify=verify)
    todo = [(s, root, plan, verify) for s in jobs[:: -1 if verify else 1]]
    with ProcessPoolExecutor(workers) as pool:
        sealed = dict(pool.map(_one, todo))
    stats, stages = Counter(), {}
    for name, seal in sorted(sealed.items()):
        r = p.load(root / "cases" / (name + ".json"), seal)["result"]
        stats.update(
            unchanged=int(r["unchanged"]),
            fallbacks=len(r["fallback"]),
            archived=r["archive_checked"],
        )
        for k, v in r["stages"].items():
            stages.setdefault(k, Counter())[v["decision"]] += 1
    if code != sources() or len(jobs) != len(sealed) or stats["unchanged"] != len(jobs):
        raise ValueError("Incomplete or changed experiment")
    summary = {
        "counts": dict(stats),
        "decisions": {k: dict(v) for k, v in stages.items()},
    }
    digest = p.save(
        root / "report.json", {"plan": plan, "jobs": sealed, **summary}, verify=verify
    )
    return {"seal": digest, **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "base", "routed", "primary", "pin", "root"):
        parser.add_argument(
            "--" + key, type=str if key == "pin" else Path, required=True
        )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
