"""Run both complete protected pipelines before opening any omitted-event scores.

Construct afresh in each arm. Keep the ordinary intervention recovery, warnings,
forecast guards and two-parent menu. Only the numerical fitter changes.
"""

from __future__ import annotations

import argparse
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import adaptive_fitting
from autoformalism.staged_topology import content_hash
from scripts import run_response_rehearsal as study

ARMS = ("control", "adaptive")
TASKS = study.base.TASKS


def mode(arm: str):
    """Set the fitter inside each worker, including when using spawn."""
    if arm not in ARMS:
        raise ValueError("Unknown fitting arm")
    return adaptive_fitting.activate() if arm == "adaptive" else nullcontext()


def _policy() -> dict:
    settings = study.base.POLICY
    return study.engine._policy(
        settings["parents"], settings["calls"], joint=True, guarded=True
    )


def plan(tasks: tuple[str, ...] = TASKS) -> dict:
    """Require the original budgets, seeds, proposal policy and guards in both arms."""
    control = _policy()
    with mode("adaptive"):
        adaptive = _policy()
    if (
        "adaptive_fitting" in control
        or adaptive != control | {"adaptive_fitting": adaptive_fitting.POLICY}
        or _policy() != control
    ):
        raise ValueError("Only the adaptive fitting option may differ between arms")
    return {
        "protocol": "paired-adaptive-protected-1",
        "launcher": content_hash(Path(__file__).read_text()),
        "response": study.plan(tasks, None, protected=True),
        "arms": {"control": control, "adaptive": adaptive},
        "training_only": True,
        "promote": False,
    }


def _manifest(plan: dict, arm: str) -> dict:
    return plan["response"] | {
        "experiment": {"identity": plan["artifact_sha256"], "arm": arm}
    }


def _cpu() -> float:
    """Include completed child processes from the protected response step."""
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + child.ru_utime + child.ru_stime


def _one(job: tuple) -> tuple[str, str, str]:
    root, arm, name, fold, omitted, pin, implementation, expected = job
    dst = root / arm
    here = dst / name / fold
    fresh = not here.exists()
    print("Starting", arm, name, fold, flush=True)
    start, cpu = time.monotonic(), _cpu()
    with mode(arm):
        if _policy() != expected:
            raise ValueError("Different worker fitting policy")
        label, digest = study._one(
            (dst, None, name, fold, omitted, pin, None, implementation, True)
        )
    elapsed = time.monotonic() - start
    path = here / "timing.json"
    if not path.exists():
        sealed_write(
            path,
            {
                "choice": digest,
                "elapsed_seconds": elapsed if fresh else None,
                "cpu_seconds": _cpu() - cpu if fresh else None,
            },
        )
    if sealed_read(path)["choice"] != digest:
        raise ValueError("Timing from a different choice")
    print("Completed", arm, label, f"{elapsed:.1f}s", flush=True)
    return arm, label, digest


def _jobs(root: Path, protocol: dict, tasks: tuple[str, ...]):
    """Interleave the two searches. Neither worker receives the other's results."""
    construction = protocol["response"]["construction"]
    index = 0
    for name in tasks:
        for fold, omit in construction["cases"][name]["splits"].items():
            for arm in ARMS if index % 2 == 0 else ARMS[::-1]:
                yield (
                    root,
                    arm,
                    name,
                    fold,
                    omit,
                    content_hash(_manifest(protocol, arm)),
                    construction["implementation"],
                    protocol["arms"][arm],
                )
            index += 1


def _evidence(folder: Path, digest: str, pin: str, omit: list, policy: dict):
    """Bind the forecast choice to the actual parent identities and fitting rows."""
    choice = sealed_read(folder / "choice.json")
    coverage = sealed_read(folder / "coverage.json")
    if (
        choice["artifact_sha256"] != digest
        or choice["coverage"] != coverage["artifact_sha256"]
        or coverage["plan"] != pin
        or choice["plan"] != pin
        or choice["omitted"] != omit
        or coverage["input"]["omitted"] != omit
        or (choice["model"] is None) != (choice["route"] == "abstain")
    ):
        raise ValueError("Unbound forecast decision")
    parents = None
    if choice["joint"] is not None:
        directory = folder / "joint"
        decision = sealed_read(directory / "decision.json")
        manifest = sealed_read(directory / "plan.json")
        if (
            decision["artifact_sha256"] != choice["joint"]
            or decision["plan"] != manifest["artifact_sha256"]
            or manifest["policy"] != policy
            or manifest["input"] != coverage["input"]
        ):
            raise ValueError("Mismatched joint fit")
        parents = [b["parent"]["spec_sha256"] for b in decision.get("branches", [])]
    elif choice["model"] or not (coverage["screen"] or {}).get("blockers"):
        raise ValueError("Missing construction decision")
    return coverage["input"], coverage["screen"], parents


def _paired(root: Path, protocol: dict, choices: dict) -> None:
    """Check every label, including missing input evidence and abstentions."""
    cases = protocol["response"]["construction"]["cases"]
    splits = {
        f"{n}/{f}": omit
        for n, case in cases.items()
        for f, omit in case["splits"].items()
    }
    if any(choices[arm].keys() != splits.keys() for arm in ARMS):
        raise ValueError("Incomplete paired rehearsal")
    for label, omit in splits.items():
        left, right = (
            _evidence(
                root / arm / label,
                choices[arm][label],
                content_hash(_manifest(protocol, arm)),
                omit,
                protocol["arms"][arm],
            )
            for arm in ARMS
        )
        if left != right:
            raise ValueError(f"Changed training input, screen or parent set in {label}")


def verify(root: Path, tasks: tuple[str, ...] = TASKS) -> dict:
    """Require two complete, authenticated training locks before assessment."""
    lock = sealed_read(root / "locked.json")
    protocol = sealed_read(root / "plan.json")
    if (
        lock["plan"] != protocol["artifact_sha256"]
        or lock["arms"].keys() != set(ARMS)
        or protocol["response"]["construction"]["cases"].keys() != set(tasks)
    ):
        raise ValueError("Unbound paired study")
    choices = {}
    for arm in ARMS:
        manifest = sealed_read(root / arm / "plan.json")
        index = sealed_read(root / arm / "locked.json")
        if (
            manifest["artifact_sha256"] != content_hash(_manifest(protocol, arm))
            or index["plan"] != manifest["artifact_sha256"]
            or index["artifact_sha256"] != lock["arms"][arm]
        ):
            raise ValueError("Wrong arm lock")
        choices[arm] = index["choices"]
    _paired(root, protocol, choices)
    if content_hash(plan(tasks)) != lock["plan"]:
        raise ValueError("Study input or implementation changed")
    return lock


def run(root: Path, workers: int = 8, tasks: tuple[str, ...] = TASKS) -> dict:
    """Resume ordinary per-stage receipts and freeze the complete paired roster."""
    if not 1 <= workers <= 16:
        raise ValueError("Expected 1 to 16 workers")
    with ExitStack() as stack:
        stack.enter_context(_lock(root))
        protocol = sealed_write(root / "plan.json", plan(tasks))
        pins = {}
        choices: dict[str, dict] = {}
        for arm in ARMS:
            stack.enter_context(_lock(root / arm))
            pins[arm] = sealed_write(
                root / arm / "plan.json", _manifest(protocol, arm)
            )["artifact_sha256"]
            choices[arm] = {}
        print("Registered", protocol["artifact_sha256"], flush=True)
        jobs = _jobs(root, protocol, tasks)
        mapper = map
        if workers > 1:
            mapper = stack.enter_context(ProcessPoolExecutor(max_workers=workers)).map
        for arm, label, digest in mapper(_one, jobs):
            choices[arm][label] = digest
        _paired(root, protocol, choices)
        if content_hash(plan(tasks)) != protocol["artifact_sha256"]:
            raise ValueError("Changed rehearsal during training")
        arms = {
            arm: sealed_write(
                root / arm / "locked.json", {"plan": pins[arm], "choices": choices[arm]}
            )["artifact_sha256"]
            for arm in ARMS
        }
        return sealed_write(
            root / "locked.json", {"plan": protocol["artifact_sha256"], "arms": arms}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
