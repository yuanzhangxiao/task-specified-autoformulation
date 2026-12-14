"""Measure actual peak times and preservation on the twelve fitting events."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import recovery_peak_timing as timing
from autoformalism.research import revision_qualification as qualification
from autoformalism.research.staged_fitting import _settled
from autoformalism.staged_topology import content_hash
from scripts import probe_local_peak as pilot
from scripts.run_public_cstr_discovery import checkpoint


def _review(inputs, old, shots):
    """Score every trial on the same unmodified training objective."""
    _, item, rows = inputs
    if old["fit_ids"] != [r["trajectory_id"] for r in rows]:
        raise ValueError("Different training events")
    obj = pilot.source.runner.search.prepare(
        *inputs, pilot.source.runner.search.SETTINGS["seed"]
    )
    e = obj.engine
    e.set_resolution(old["fit"]["rk4_substeps"])
    baseline = e.replay({"parameters": old["fit"]["parameters"]})[1]
    events = {
        c["trajectory_id"]: qualification.checks.error([c], e.scales)[0]
        for c in baseline["curves"]
    }
    dose = old["feedback"]["early_doses"][0]
    reports = {}
    for name, shot in shots.items():
        branch = qualification._arm(obj, item, "protected", [[shot]], None)
        record = {
            "passed": branch["passed"],
            "reasons": branch["reasons"],
            "attempt": branch["attempts"][0],
            "loss": branch.get("loss"),
            "timing": None,
            "regressions": None,
            "corrected": False,
        }
        reports[name] = record
        if branch["fit"] is None:
            continue
        replay = e.replay({"parameters": branch["fit"]["parameters"]})[1]
        measured = timing.timing(rows, replay["curves"])
        if measured["groups"].keys() != old["branches"][0]["timing"]["groups"].keys():
            raise ValueError("Different eligible meal doses")
        errors = {
            k: measured["events"][k]["error_minutes"]
            for group in measured["groups"].values()
            for k in group["events"]
        }
        scores = branch["metrics"]["by_event"]
        regressions = [
            k for k in events if scores[k] > pilot.peaks.FACTOR * events[k] + 1e-12
        ]
        record.update(
            nmse=replay["nmse"],
            timing=errors,
            regressions=regressions,
            peak_times={
                k: measured["events"][k]["predicted_time"]
                for k in measured["groups"][dose]["events"]
            },
            changed_input_passed=branch["metrics"]["adequate"],
            by_event=scores,
            corrected=branch["passed"]
            and not regressions
            and all(
                x is not None and abs(x) <= timing.TOLERANCE_MIN
                for x in errors.values()
            ),
        )
    reliable = _settled({"attempts": [b["attempt"] for b in reports.values()]})
    return {
        "branches": reports,
        "paired_stop": reliable,
        "supported": reliable and all(b["corrected"] for b in reports.values()),
    }


def _job(args):
    root, plan, key, weight, inputs, old = args
    name = f"{key}-{weight}"
    shots = {}
    for start in pilot.STARTS:
        label = f"{key}-{start}-{weight}"
        row = sealed_read(root / "runs" / f"{label}.json")
        manifest = plan["search"]
        if content_hash(row["result"]) != manifest["runs"][label] or row[
            "upstream"
        ] != content_hash([manifest["plan"], label]):
            raise ValueError("Different search result")
        shots[start] = row["result"]
    record = checkpoint(
        root / "review",
        name,
        content_hash([plan, name]),
        partial(_review, inputs, old, shots),
    )
    return name, record


def run(root: Path, workers: int) -> dict:
    search = pilot.run(root, workers)
    with _lock(root):
        cases = pilot.intake()
        plan = sealed_write(
            root / "review-plan.json",
            {
                "search": search,
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        queue = [
            (root, plan, k, w, inputs, prior)
            for k, (inputs, prior) in cases.items()
            for w in pilot.WEIGHTS
        ]
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, queue))
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "results": results,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=pilot.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
