"""Compare locked model exports with independent public mechanism checks."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import review_interpreted_routes as independent
from scripts import run_joint_rehearsal as study


def review(root: Path) -> dict:
    """Read rubrics only after assessment. Never substitute a runner-up."""
    report = sealed_read(root / "assessment.json")
    plan = sealed_read(root / "plan.json")
    completed = sealed_read(root / "completed.json")
    pin = sealed_read(root / "evaluation" / "plan.json")
    if (
        not report["training_only"]
        or completed["plan"] != plan["artifact_sha256"]
        or pin["completed"] != completed["artifact_sha256"]
        or report["evaluation"] != pin["artifact_sha256"]
        or report["cases"].keys() != plan["cases"].keys()
    ):
        raise ValueError("Wrong review inputs")
    audits = {}
    for task, case in report["cases"].items():
        for fold, detail in case["folds"].items():
            if detail["status"] != "selected":
                continue
            directory = root / task / fold
            record = sealed_read(root / "evaluation" / task / f"{fold}.json")
            model = sealed_read(directory / "model.json")
            decision = sealed_read(directory / "decision.json")
            key = f"{task}/{fold}"
            _, train, identity = study.engine._input(task, detail["omitted"])
            training = sealed_read(directory / "plan.json")
            if (
                identity != training["input"]
                or training["artifact_sha256"] != decision["plan"]
                or completed["decisions"][key] != decision["artifact_sha256"]
                or decision["artifact_sha256"] != record["decision"]
                or record["artifact_sha256"] != detail["assessment"]
                or model["artifact_sha256"] != decision["model"]
            ):
                raise ValueError("Changed forecast or fitting complement")
            packet = study.engine.intake.public.PUBLIC / identity["release"]
            audits[key] = independent.audit(
                packet, model["contract"], model["spec"], model["fit"], train
            )
    return sealed_write(
        root / "review.json",
        {
            "assessment": report["artifact_sha256"],
            "reviewer": content_hash(Path(independent.__file__).read_text()),
            "exports": audits,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    for label, result in review(cli.parse_args().root)["exports"].items():
        print(label, result["status"])
