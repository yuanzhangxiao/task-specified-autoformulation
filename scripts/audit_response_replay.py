"""Check finer time steps on rejected training checkpoints without changing fits."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import score_response_rehearsal as scoring

study = scoring.study
trials = study.response_trials


def _inspect(engine, pair: dict, attempt: dict) -> dict:
    """Hold every parameter fixed. Stop at the first reproducible replay."""
    first = attempt["steps"]
    answers = []
    for step in (2, 4, 8, 16, 32, 64):
        if step < first:
            continue
        engine.set_resolution(step)
        point = {"parameters": attempt["parameters"]}
        replay = engine.replay(point)
        answer = {"steps": step, "reasons": point["replay_reasons"]}
        answers.append(answer)
        if replay:
            fit, check = replay
            result = trials.fitting._describe(engine, fit, check)
            trace = trials._trace(check["curves"], pair)
            answer.update(
                trace=trace,
                nmse=check["nmse"],
                gap=result["grid_gap"],
                at_peak=trace["at_peak"],
                relative_rmse=trace["relative_rmse"],
                remaining=result["reasons"],
            )
            break
    if answers[0]["reasons"] != attempt["replay_reasons"]:
        raise ValueError("Original rejection did not reproduce")
    return {"start": attempt["start"], "grids": answers}


def run(root: Path, reuse: Path | None, tasks: tuple = study.base.TASKS) -> dict:
    """Restrict the audit to confirmations rejected by the resolution check."""
    _, lock, choices = scoring.verify(root, tasks, reuse)
    folder = root / "diagnostics" / "resolution-traces"
    plan = sealed_write(
        folder / "plan.json",
        {
            "lock": lock["artifact_sha256"],
            "code": content_hash(Path(__file__).read_text()),
            "verification": content_hash(Path(scoring.__file__).read_text()),
        },
    )
    results = {}
    for label, choice in choices.items():
        confirmation = choice.get("confirmation")
        if not confirmation:
            continue
        row = confirmation["row"]
        spec = confirmation["spec"]
        study._parent(root / label, row, spec)
        text, train, _ = study.engine._input(label.split("/")[0], choice["omitted"])
        _, contract = study.engine.prose_reader.incumbent(text, train)
        pair = choice["trials"][confirmation["parent"]]["pair"]
        for phase in ("fits", "recovery"):
            receipt = sealed_read(root / label / phase / "response.json")["result"]
            data = (
                receipt
                if phase == "fits"
                else receipt.get("declined_result") or receipt.get("result")
            )
            if not data:
                continue
            for i, attempt in enumerate(data["attempts"]):
                if attempt.get("replay_reasons") != ["resolution_unverified"]:
                    continue
                engine = trials._engines(
                    {"contract": contract, "train": train}, spec, data["seed"]
                )[0]
                name = f"{phase}-{i}"
                results[f"{label}/{name}"] = study.engine.storage.checkpoint(
                    folder / label,
                    name,
                    content_hash([plan, choice["artifact_sha256"], attempt]),
                    partial(_inspect, engine, pair, attempt),
                )
    return sealed_write(
        folder / "summary.json",
        {"plan": plan["artifact_sha256"], "diagnostic_only": True, "results": results},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    cli.add_argument("--reuse", type=Path)
    args = cli.parse_args()
    with _lock(args.root):
        print(run(args.root, args.reuse)["artifact_sha256"])
