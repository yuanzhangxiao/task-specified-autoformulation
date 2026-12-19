"""Lock a parent-width experiment on every complement of the protected rehearsal.

Only use the historical plan, fold membership, common parents and training inputs.
Keep the original algorithm and every forecast untouched. No scoring in this file.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_locks as locks
from scripts import run_parent_breadth as search

POLICY = {
    "protocol": "protected-parent-breadth-panel-1",
    "search": search.POLICY,
    "budget": 8000,
    "control": "exhaustive six on full labels only, outside comparison",
    "assessment": "strict finalist per width, no fallback, no rerank",
    "compare": "against width two and the separate protected pipeline",
    "promotion": False,
    "report": "coverage, individual errors, worst, extrema, review and budget",
}


def identity() -> dict:
    """Pin the additional training reader as well as the existing solver."""
    return search._code() | {
        "panel": {
            p.name: content_hash(p.read_text())
            for p in map(Path, (__file__, locks.__file__, locks.receipts.__file__))
        }
    }


def cohort(source: Path) -> dict:
    """Require every label including those without admissible models."""
    plan, lock = locks.receipts._index(source)
    if set(plan["construction"]["cases"]) != set(search.study.TASKS):
        raise ValueError("Incomplete task panel")
    return locks._inventory(plan, lock)


def subset(source: Path, label: str, prior: dict) -> tuple[str, list, dict]:
    """Verify the retained rows and public prompt without decoding excluded events."""
    task, _ = label.split("/")
    item = sealed_read(source / label / "choice.json")
    receipt = sealed_read(source / label / "coverage.json")
    data = receipt["input"]
    if (
        item["artifact_sha256"] != prior["choices"][label]
        or item["coverage"] != receipt["artifact_sha256"]
        or receipt["plan"] != item["plan"]
        or item["plan"] != prior["plan"]
        or data["omitted"] != prior["splits"][label]
        or data["omitted"] != item["omitted"]
        or data["events"] != prior["events"][label]
    ):
        raise ValueError("Unbound fitting complement")
    _, train = locks._input(task, data, receipt["screen"])
    text = (
        search.engine.intake.public.PUBLIC / data["release"] / "proposer_prompt.txt"
    ).read_text()
    if content_hash(text) != data["prompt_sha256"]:
        raise ValueError("Changed prompt")
    return text, train, data


def check_pool(packet: dict, data: dict, archived: list | None) -> None:
    """Preserve the original proposals, including the tentative second edit."""
    if (
        packet["data"] != data
        or content_hash(packet["train"]) != data["fold_sha256"]
        or [r["exact"] for r in packet["pool"][:2]] != packet["previous"]
        or len({r["structure"] for r in packet["pool"]}) != len(packet["pool"])
        or (archived is None and not packet["blockers"])
        or (archived is not None and packet["previous"] != archived)
    ):
        raise ValueError("Changed fitting data or registered parent roster")


def fit(source: Path, root: Path, label: str, pin: str) -> dict:
    """Use per-stage checkpoints, counting reused work for every invoking width."""
    plan = sealed_read(root / "plan.json")
    if plan["artifact_sha256"] != pin or plan["policy"] != POLICY:
        raise ValueError("Wrong panel plan")
    text, train, data = subset(source, label, plan["source"])
    here = root / label
    with _lock(here):
        key = content_hash([pin, label, data])
        packet, elapsed = search._timed(
            here,
            "pool",
            key,
            partial(search.pools.prepare_subset, text, train, data),
        )
        archived = search.pools._archived(source.parent / "joint" / label, data)
        check_pool(packet, data, archived)
        link = content_hash([key, packet])
        arms = {}
        times = {"generation": elapsed}
        for width in search.SIZES:
            arm, duration = search._arm(
                here, link, packet, width, POLICY["budget"], label.endswith("/full")
            )
            if arm["roster"] != [x["exact"] for x in packet["pool"][:width]]:
                raise ValueError("Roster mismatch")
            arms[str(width)] = arm
            times[str(width)] = duration
            print(label, width, arm["calls"], arm["winner"], flush=True)
        sealed_write(here / "elapsed.json", times)
        return sealed_write(
            here / "summary.json",
            {
                "plan": pin,
                "packet": link,
                "label": label,
                "arms": arms,
                "blockers": packet["blockers"],
                "archived": archived,
            },
        )


def run(source: Path, root: Path, workers: int) -> dict:
    """Seal the entire comparison before any omitted-event assessment."""
    if root.resolve().is_relative_to(source.parent.resolve()):
        raise ValueError("Keep rehearsal immutable")
    with _lock(root):
        plan = sealed_write(
            root / "plan.json",
            {"source": cohort(source), "policy": POLICY, "code": identity()},
        )
        pin = plan["artifact_sha256"]
        print("Registered", pin, flush=True)
        cases = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = {t: i for i, t in enumerate(search.study.TASKS)}
            labels = sorted(
                plan["source"]["labels"],
                key=lambda s: (tasks[s.split("/")[0]], not s.endswith("/full"), s),
            )
            jobs = [pool.submit(fit, source, root, label, pin) for label in labels]
            for job in as_completed(jobs):
                record = job.result()
                cases[record["label"]] = record["artifact_sha256"]
        if (
            plan["source"] != cohort(source)
            or plan["code"] != identity()
            or cases.keys() != plan["source"]["choices"].keys()
        ):
            raise ValueError("Incomplete or changed experiment")
        return sealed_write(root / "locked.json", {"plan": pin, "choices": cases})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    print(run(args.source, args.root, args.workers)["artifact_sha256"])
