"""Replay this development study with external pins and a separate output tree."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import (
    archive,
    budget_study,
    controls,
    example,
    figure,
    grid_study,
    predictive_study,
    report,
    study,
)


def run(source: Path, dest: Path, *, verify: bool = False) -> dict:
    """Resume or check the historical receipts. Verification recomputes each stage."""
    archive.disjoint(source, dest)
    a = dest / "replay"
    p = dest / "planning-input"
    pins = report.release()

    def check(stage: str, identity: str):
        if pins[stage] != identity:
            raise ValueError(f"Different reference for stage {stage}")
        print(f"Checked {stage} {identity}", flush=True)

    check(
        "DESIGN",
        archive.commit(
            source, a, pins["TRAINING"], pins["INTERPRETATIONS"], verify=verify
        ),
    )
    check(
        "PILOTS",
        predictive_study.export(source, a, p, pins["DESIGN"], pins["SENSORS"], verify),
    )
    check(
        "PREDICTIVE",
        predictive_study.plan_all(p, dest / "planning", pins["PILOTS"], verify),
    )
    check(
        "RESULTS", study.run(source, a, pins["DESIGN"], pins["SENSORS"], verify=verify)
    )
    check("COVERAGE", grid_study.run(source, a, pins["RESULTS"], verify=verify))
    check("BUDGETS", budget_study.run(source, a, pins["RESULTS"], verify=verify))
    check("CONTROLS", controls.run(dest / "controls", verify=verify))
    example.run(dest / "example-sealed", verify)
    contents = report.assemble(source, dest)
    files = {
        "REPORT.html": report.render(contents),
        "SUMMARY.csv": report.table(contents),
        "EVIDENCE.png": figure.render(contents),
    }
    report.publish(dest, files, verify)
    return {name: ids.sha(dest / name) for name in files}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
