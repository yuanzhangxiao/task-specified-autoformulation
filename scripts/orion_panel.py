"""Lock a protected comparison before scoring any withheld training targets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import (
    forecast_decision,
    joint_forecast_score,
    matched_locks,
    orion_fitting,
    orion_training,
    score_matched_revisions,
)
from scripts import orion_complements as panel

ARMS = ("baseline", "recovery")


def _finish(job: tuple) -> str:
    folder, _, _, _, parents, calls = job
    text, train = panel.inputs(job)
    run = partial(
        orion_fitting.fit_public, folder, text, train, parents=parents, calls=calls
    )
    choice = panel.timed(folder, "finish", run)
    print(folder, choice["route"], choice["stage"], flush=True)
    return choice["artifact_sha256"]


def _plans(root: Path) -> tuple[dict, dict]:
    """Bind all folds, including the full fit and any abstentions."""
    manifest = sealed_read(root / "panel.json")
    joint = sealed_read(root / "joint.json")
    required = {
        f"{key}/{name}"
        for key, case in manifest["cases"].items()
        for name in case["folds"]
    }
    if (
        manifest["code"] != content_hash(Path(panel.__file__).read_text())
        or manifest["reader"] != content_hash(Path(matched_locks.__file__).read_text())
        or manifest["training"] != orion_training._identity(None)
        or joint["panel"] != manifest["artifact_sha256"]
        or required != joint["decisions"].keys()
    ):
        raise ValueError("Changed or incomplete joint panel")
    return manifest, joint


def lock(root: Path, directories: list[Path], workers: int = 1) -> dict:
    """Complete every path from the same prompts and training complements."""
    if workers not in (1, 2):
        raise ValueError("Use one or two workers for confirmation")
    with _lock(root):
        manifest, joint = _plans(root)
        plan = sealed_write(
            root / "comparison.json",
            {
                "joint": joint["artifact_sha256"],
                "panel": manifest["artifact_sha256"],
                "implementation": orion_fitting.implementation(),
                "scoring": _scoring_identity(),
                "arms": list(ARMS),
            },
        )
        pending = panel.jobs(root, directories, manifest)
        with ProcessPoolExecutor(workers) as pool:
            choices = list(pool.map(_finish, pending))
        index = {
            str(job[0].relative_to(root)): value
            for job, value in zip(pending, choices, strict=True)
        }
        if index.keys() != joint["decisions"].keys():
            raise ValueError("Missing fold")
        for key, digest in joint["decisions"].items():
            if sealed_read(root / key / "baseline.json")["joint"] != digest:
                raise ValueError("Joint checkpoint changed")
        return sealed_write(
            root / "locked.json",
            {"comparison": plan["artifact_sha256"], "choices": index},
        )


def _scoring_identity() -> dict:
    return {
        p.name: content_hash(p.read_text())
        for p in (
            Path(__file__),
            Path(forecast_decision.__file__),
            Path(joint_forecast_score.__file__),
            Path(score_matched_revisions.__file__),
        )
    }


def _choices(root: Path, manifest: dict, joint: dict) -> tuple[str, dict]:
    """Check the entire ledger, with no forecast calls or outcome reads."""
    plan = sealed_read(root / "comparison.json")
    locked = sealed_read(root / "locked.json")
    if (
        plan["scoring"] != _scoring_identity()
        or plan["panel"] != manifest["artifact_sha256"]
        or plan["joint"] != joint["artifact_sha256"]
        or plan["implementation"] != orion_fitting.implementation()
        or plan["arms"] != list(ARMS)
        or locked["comparison"] != plan["artifact_sha256"]
        or locked["choices"].keys() != joint["decisions"].keys()
    ):
        raise ValueError("Unbound comparison")
    choices = {}
    for key, digest in locked["choices"].items():
        label, name = key.split("/")
        path = root / key
        choice = sealed_read(path / "choice.json")
        spec = sealed_read(path / "plan.json")
        prior = sealed_read(path / "baseline.json")
        task = manifest["cases"][label]
        split = task["folds"][name]
        if (
            digest != choice["artifact_sha256"]
            or spec["artifact_sha256"] != choice["plan"]
            or spec["implementation"] != plan["implementation"]
            or spec["joint"] != manifest["training"]
            or spec["prompt_sha256"] != task["prompt"]
            or spec["policy"] != manifest["policy"]
            or spec["events"] != split["train"]
            or spec["fold_sha256"] != split["sha256"]
            or spec["recovery"] is not True
            or prior["plan"] != choice["plan"]
            or prior["artifact_sha256"] != choice["baseline"]["receipt"]
            or prior["joint"] != joint["decisions"][key]
            or prior["model"] != choice["baseline"]["model"]
            or prior["route"] != choice["baseline"]["route"]
        ):
            raise ValueError("Wrong fold or changed choice")
        choices[key] = choice
    return locked["artifact_sha256"], choices


def _cost(folder: Path, choice: dict, decision: str) -> dict:
    stages = {}
    for stage, expected in (("joint", decision), ("finish", choice["artifact_sha256"])):
        data = sealed_read(folder / f"{stage}-timing.json")
        if data["result"] != expected:
            raise ValueError("Timing identity changed")
        stages[stage] = data["seconds"]
    return {"wall_seconds": stages, "work": choice["work"]}


def _score_one(choice: dict, hold: list) -> list:
    if choice["route"] == "abstain":
        return [
            {
                "event": r["trajectory_id"],
                "status": "abstained",
                "route": "abstain",
                "reason": choice["reason"],
            }
            for r in hold
        ]
    return [
        r | {"route": choice["route"]}
        for r in joint_forecast_score.score_fold(choice["model"], hold)
    ]


def score(root: Path, directories: list[Path]) -> dict:
    """Reopen training outcomes only after the comparison is locked."""
    with _lock(root):
        manifest, joint = _plans(root)
        pin, choices = _choices(root, manifest, joint)
        paths = panel.jobs(root, directories, manifest)
        summary = {}
        for folder, directory, key, _, _, _ in paths:
            if folder.name != "full":
                continue
            label = folder.parent.name
            case = manifest["cases"][label]
            _, source = panel.files(directory)
            rows = matched_locks._subset(source, case["folds"]["full"]["train"])
            if (
                content_hash(rows) != case["folds"]["full"]["sha256"]
                or key != case["prompt"]
            ):
                raise ValueError("Changed training data")
            ids = [row["trajectory_id"] for row in rows]
            groups = panel.complements(ids)
            if {k: s["hold"] for k, s in case["folds"].items()} != groups:
                raise ValueError("Changed omissions")
            events = {arm: {} for arm in ARMS}
            fits = {}
            for fold, excluded in groups.items():
                entry = f"{label}/{fold}"
                choice = choices[entry]
                hold = [r for r in rows if r["trajectory_id"] in excluded]
                complement = [r for r in rows if r["trajectory_id"] not in excluded]
                if content_hash(complement) != case["folds"][fold]["sha256"]:
                    raise ValueError("Changed training complement")
                fits[fold] = {
                    "baseline": choice["baseline"]["route"],
                    "recovery": choice["route"],
                    "reason": choice["reason"],
                    "stage": choice["stage"],
                    "winner": [
                        c["selected"] for c in choice["comparisons"] if c["selected"]
                    ],
                    "cost": _cost(root / entry, choice, joint["decisions"][entry]),
                }
                if not hold:
                    continue
                for arm, selection in zip(
                    ARMS, (choice["baseline"], choice), strict=True
                ):
                    scored = _score_one(selection, hold)
                    if [r["event"] for r in scored] != excluded:
                        raise ValueError("Unexpected event order")
                    sealed_write(
                        root / "scores" / label / fold / f"{arm}.json",
                        {"locked": pin, "rows": scored},
                    )
                    events[arm].update(
                        {
                            r["event"]: {
                                k: v
                                for k, v in r.items()
                                if k not in ("observed", "predicted", "time")
                            }
                            for r in scored
                        }
                    )
            stats = {}
            for arm, rows_by_id in events.items():
                if set(rows_by_id) != set(ids):
                    raise ValueError("Incomplete forecast ledger")
                ledger = [rows_by_id[k] for k in ids]
                stats[arm] = forecast_decision.summarize(
                    ledger, fits["full"][arm] != "abstain"
                ) | {
                    "failed": sum(r["status"] == "failed" for r in ledger),
                }
            summary[label] = {
                "fits": fits,
                "events": events,
                "stats": stats,
                "paired": score_matched_revisions._paired(*(events[k] for k in ARMS)),
            }
        return sealed_write(
            root / "summary.json",
            {"locked": pin, "training_only": True, "cases": summary},
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=["lock", "score"])
    cli.add_argument("directories", nargs="+", type=Path)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=[1, 2], default=1)
    args = cli.parse_args()
    if args.command == "lock":
        report = lock(args.root, args.directories, args.workers)
    else:
        report = score(args.root, args.directories)
        for label, case in report["cases"].items():
            print(label, case["stats"])
    print(report["artifact_sha256"])


if __name__ == "__main__":
    main()
