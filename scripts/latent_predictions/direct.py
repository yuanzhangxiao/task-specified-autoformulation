"""Stage or recheck a matched direct-answer control, independent of the main run."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.latent_hybrid import worker

from . import direct_worker, pair_worker, questions, stage


def joined(folder: Path, pin: str) -> dict:
    """Recreate the secondary batch from the original externally pinned packets."""
    head, _, _ = stage.read(folder, pin)
    common = None
    packets, groups = {}, []
    for job, ref in sorted(head["jobs"].items()):
        source = read_json(folder / "jobs" / job / "plan.json")
        if worker.digest(source) != ref:
            raise ValueError("Mismatched question batch")
        rows = source.pop("packets")
        if rows.keys() & packets.keys() or (common and common != source):
            raise ValueError("Inconsistent public batches")
        packets.update(rows)
        groups.append(sorted(rows))
        common = source
    if not common:
        raise ValueError("Missing primary batches")
    return common | {
        "direct": ids.sha(Path(direct_worker.__file__)),
        "registration": ids.sha(
            stage.PROTOCOL.with_name("PHASE_C_LATENT_PREDICTIONS_CONTROLS.md")
        ),
        "mode": "direct",
        "packets": packets,
        "groups": groups,
    }


def build(root: Path, plan: dict) -> str:
    """Reproduce the primary launch environment, changing only the request adapter."""
    root.mkdir(parents=True, exist_ok=True)
    launch = Path(worker.__file__).with_name("run.sh").read_bytes()
    if launch.count(b"python3 worker.py ") != 1:
        raise ValueError("Unexpected launcher")
    files = {
        "plan.json": json.dumps(plan, sort_keys=True).encode(),
        "worker.py": Path(worker.__file__).read_bytes(),
        "pair_worker.py": Path(pair_worker.__file__).read_bytes(),
        "direct_worker.py": Path(direct_worker.__file__).read_bytes(),
        "run.sh": launch.replace(b"python3 worker.py ", b"python3 direct_worker.py "),
    }
    for name, payload in files.items():
        path = root / name
        if path.is_symlink() or (path.exists() and path.read_bytes() != payload):
            raise ValueError("Different staged file")
        if not path.exists():
            with path.open("xb") as fp:
                fp.write(payload)
    return worker.digest(plan)


def replies(root: Path, plan: dict) -> dict:
    """Match each reply to the requested mode, preserving incomplete final answers."""
    if read_json(root / "plan.json") != plan:
        raise ValueError("Unexpected direct plan")
    previous = worker.requests
    try:
        direct_worker.attach(worker, pair_worker)
        records = worker.receipts(root / "calls.jsonl", plan)
        if records.keys() != dict(worker.requests(plan)).keys():
            raise ValueError("Incomplete direct run")
    finally:
        worker.requests = previous
    result = {}
    for name, rec in sorted(records.items()):
        key, seed, side = name.split("-")
        status, answer = questions.parse(rec, plan["packets"][key]["schema"])
        elapsed = float(rec["seconds"])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("Invalid timing")
        result.setdefault(key, []).append(
            {
                "side": int(side),
                "seed": int(seed),
                "status": status,
                "answer": answer,
                "tokens": rec["usage"]["total_tokens"],
                "seconds": elapsed,
                "receipt": worker.digest(rec),
            }
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["build", "audit"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("design")
    a = cli.parse_args()
    plan = joined(a.folder, a.design)
    job = a.folder / "jobs" / "direct"
    if a.action == "build":
        print(
            len(list(direct_worker.batch(worker, pair_worker, plan))), build(job, plan)
        )
    else:
        record = {
            "records": replies(job, plan),
            "design": a.design,
            "mode": "direct",
            "plan": worker.digest(plan),
        }
        print(ids.write(a.folder / "direct.json", record)[ids.DIGEST])


if __name__ == "__main__":
    main()
