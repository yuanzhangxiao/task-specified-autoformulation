"""Secondary stress check with one largest input waveform omitted per eligible panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import matched_locks, orion_fitting, orion_training
from scripts import orion_complements as panel
from scripts import orion_panel as comparison


def highest(rows: list[dict]) -> dict | None:
    """Use schedules only, requiring a zero control and three lower amplitudes."""
    candidates = []
    for driver in sorted(rows[0]["inputs"]):
        controls = set()
        groups = defaultdict(dict)
        heights = {}
        for row in rows:
            x = row["inputs"][driver]
            name = row["trajectory_id"]
            context = content_hash(
                [
                    row["time"],
                    row["covariates"],
                    {k: v for k, v in row["inputs"].items() if k != driver},
                ]
            )
            peak = max(x)
            heights[name] = peak
            if not any(x):
                controls.add(context)
            elif min(x) >= 0 and x[0] == 0:
                shape = tuple(round(v / peak, 10) for v in x)
                groups[context, shape][name] = peak
        for (context, _), active in groups.items():
            if context not in controls or len(set(active.values())) < 4:
                continue
            event = max(active, key=active.get)
            second = max(v for k, v in heights.items() if k != event)
            if active[event] > second:
                candidates.append(
                    (-active[event] / second, driver, event, active[event], second)
                )
    if not candidates:
        return None
    _, driver, event, peak, next_peak = min(candidates)
    return {"driver": driver, "event": event, "peak": peak, "next_peak": next_peak}


def register(root: Path, directories: list[Path]) -> tuple[dict, dict]:
    """Register every panel, including ineligible ones, independently of model fits."""
    cases, locations = {}, {}
    for directory in directories:
        prompt, _ = panel.files(directory)
        text = prompt.read_text()
        rows = orion_training.public_rows(
            text, orion_training.joint.intake.public.events(directory, "train")
        )
        ids = [r["trajectory_id"] for r in rows]
        label = content_hash([text, ids])[:16]
        if label in cases:
            raise ValueError("Duplicate amplitude panel")
        scope = highest(rows)
        hold = [scope["event"]] if scope else []
        retained = [r for r in rows if r["trajectory_id"] not in hold]
        locations[label] = directory
        cases[label] = {
            "prompt": content_hash(text),
            "source": content_hash(rows),
            "scope": scope,
            "split": {
                "train": [r["trajectory_id"] for r in retained],
                "hold": hold,
                "sha256": content_hash(retained),
            },
        }
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "orion-amplitude-1",
            "cases": cases,
            "training": orion_training._identity(None),
            "implementation": orion_fitting.implementation(),
            "study": {
                p.name: content_hash(p.read_text())
                for p in (
                    Path(__file__),
                    Path(panel.__file__),
                    Path(comparison.__file__),
                    Path(comparison.joint_forecast_score.__file__),
                )
            },
        },
    )
    return plan, locations


def run(root: Path, directories: list[Path], workers: int) -> dict:
    """Fit every eligible complement before scoring. No changes to the primary panel."""
    if workers not in (1, 2) or not directories:
        raise ValueError("Use one or two workers and public training folders")
    with _lock(root):
        plan, paths = register(root, directories)
        jobs = {
            label: (root / label, paths[label], case["prompt"], case["split"], 2, 1500)
            for label, case in plan["cases"].items()
            if case["scope"]
        }
        with ProcessPoolExecutor(workers) as pool:
            locks = dict(
                zip(jobs, pool.map(comparison._finish, jobs.values()), strict=True)
            )
        locked = sealed_write(
            root / "locked.json", {"plan": plan["artifact_sha256"], "choices": locks}
        )
        scores = {}
        for label, digest in locks.items():
            path, directory, _, split, _, _ = jobs[label]
            result = sealed_read(path / "choice.json")
            receipt = sealed_read(path / "plan.json")
            case = plan["cases"][label]
            if (
                digest != result["artifact_sha256"]
                or result["plan"] != receipt["artifact_sha256"]
                or receipt["fold_sha256"] != split["sha256"]
                or receipt["events"] != split["train"]
                or receipt["implementation"] != plan["implementation"]
                or receipt["joint"] != plan["training"]
                or receipt["prompt_sha256"] != case["prompt"]
            ):
                raise ValueError("Changed amplitude choice")
            _, source = panel.files(directory)
            hold = matched_locks._subset(source, split["hold"])
            _, retained = panel.inputs(jobs[label])
            if (
                content_hash(sorted(hold + retained, key=lambda r: r["trajectory_id"]))
                != case["source"]
            ):
                raise ValueError("Changed amplitude source")
            scores[label] = {
                "stage": result["stage"],
                "work": result["work"],
                "scope": case["scope"],
                "baseline": comparison._score_one(result["baseline"], hold)[0],
                "recovery": comparison._score_one(result, hold)[0],
            }
        return sealed_write(
            root / "summary.json",
            {
                "locked": locked["artifact_sha256"],
                "training_only": True,
                "scores": scores,
                "inapplicable": sorted(paths.keys() - scores.keys()),
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directories", type=Path, nargs="+")
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = cli.parse_args()
    report = run(args.root, args.directories, args.workers)
    for label, item in report["scores"].items():
        print(
            label,
            item["scope"],
            item["recovery"]["route"],
            item["recovery"].get("nmse"),
        )
