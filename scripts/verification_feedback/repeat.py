"""Independent optimizer executions after masking the task names, units and prose."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids

from . import choices, experiment, guard, menus, panels, priority, solver


@lru_cache(maxsize=12)
def masked(root: Path, key: str, plan: str):
    parents, _ = menus.load(root, plan)
    packet = panels.read(root / "enroll", key, parents[key])
    return packet, panels.intake(root.parent, packet, True)


def compare(earlier: dict, fresh: dict):
    """Require exact operands, whole numerical record and all scientific evidence."""
    parts = set(earlier) - {"plan", ids.DIGEST}
    if parts != fresh.keys():
        raise ValueError("Changed record structure")
    return {
        k: ids.content_hash(earlier[k]) == ids.content_hash(fresh[k])
        for k in sorted(parts)
    }


def again(job):
    root, path, key, plan, first, tag = job
    old = sealed_read(path)
    p, (t, ctx) = masked(root, key, plan)
    token = path.parent.name
    stamp = ids.content_hash([choices.source_plan({"plan": first}, p), old["option"]])
    dest = root / "repeated" / token / path.name
    if path.stem != stamp or p["token"] != token or t.brief.text:
        raise ValueError("Changed numerical input or visible prose")
    solver.check(old, old["option"], stamp)
    before = old[ids.DIGEST]
    if dest.exists():
        result = sealed_read(dest)
        if result["tag"] != tag or result["old"] != before:
            raise ValueError("Mismatched replication")
    else:
        new = solver.evaluate(t, ctx, old["option"])
        check = compare(old, new)
        digest = ids.content_hash(new | {"plan": stamp})
        result = ids.write(
            dest, {"tag": tag, "old": before, "new": digest, "same": check}
        )
    if result["old"] != result["new"] or not all(result["same"].values()):
        raise ValueError(f"Masked execution mismatch {token}/{stamp} {result['same']}")
    return stamp, result[ids.DIGEST]


def expected(root: Path, fit: str, control: str, base: str):
    index, parents, _ = experiment.read(root, fit)
    if index["plan"] != base:
        raise ValueError("Different search plan")
    extra = guard.load(root, index, fit, control)
    targets = {}
    for k, cases in index["pools"].items():
        p = panels.read(root / "enroll", k, parents[k])
        for name in cases:
            for arm in (*priority.ARMS, guard.NAME):
                records, _ = choices.trials(root, index, p, name, arm, extra)
                for r in records.values():
                    if targets.setdefault(r["stamp"], r["receipt"]) != r["receipt"]:
                        raise ValueError("Ambiguous execution")
    return targets


def study(root: Path, plan: str, workers: int, *, fit=None, control=None):
    """Checkpoint completed starts, then seal the full replication."""
    source = ids.read(root / "fit/protocol.json", plan)
    if ids.content_hash(experiment.protocol(source["menus"])) != plan:
        raise ValueError("Different optimizer or software")
    parents, _ = menus.load(root, source["menus"])
    keys = {k.split("/")[1]: k for k in parents}
    dest = root / "repeated"
    tag = ids.write(
        dest / "method.json",
        {
            "plan": plan,
            "source": ids.sha(Path(__file__)),
            "choices": ids.sha(Path(choices.__file__)),
        },
    )[ids.DIGEST]
    target = expected(root, fit, control, plan) if fit and control else None
    jobs = []
    done = {}
    for d in ("fit", "guard"):
        for path in sorted((root / d / "cache").glob("packet_*/*.json"), reverse=True):
            packet = path.parent.name
            stamp = path.stem
            if target is not None and (
                stamp not in target or ids.read(path, target[stamp])["plan"] != stamp
            ):
                raise ValueError("Off-ledger fit")
            out = dest / packet / path.name
            if out.is_file():
                record = sealed_read(out)
                pinned = (
                    target[stamp]
                    if target is not None
                    else sealed_read(path)[ids.DIGEST]
                )
                if (
                    record["tag"] != tag
                    or record["old"] != pinned
                    or record["new"] != pinned
                ):
                    raise ValueError("Inconsistent saved replay")
                done[stamp] = record[ids.DIGEST]
            else:
                jobs.append((root, path, keys[packet], source["menus"], plan, tag))
    print("Existing, new", len(done), len(jobs), flush=True)
    with ProcessPoolExecutor(workers) as pool:
        pending = [pool.submit(again, j) for j in jobs]
        try:
            for future in as_completed(pending):
                key, result = future.result()
                done[key] = result
                if len(done) % 25 == 0:
                    print("Verified", len(done), flush=True)
        except BaseException:
            for item in pending:
                item.cancel()
            raise
    if target is None:
        return f"Checkpointed {len(done)}"
    if done.keys() != target.keys():
        raise ValueError("Incomplete replication")
    return ids.write(
        dest / "index.json",
        {"fit": fit, "control": control, "method": tag, "receipts": done},
    )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fit")
    parser.add_argument("--control")
    a = parser.parse_args()
    if bool(a.fit) != bool(a.control):
        parser.error("Supply both complete receipts or neither")
    with _lock(a.root / "repeated"):
        print(study(a.root, a.plan, a.workers, fit=a.fit, control=a.control))
