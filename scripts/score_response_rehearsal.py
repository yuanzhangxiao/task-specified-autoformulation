"""Score all or none of each omitted panel after construction is locked."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import fitting_features
from autoformalism.staged_topology import content_hash
from scripts import (
    forecast_decision,
    joint_forecast_score,
)
from scripts import (
    review_interpreted_routes as review,
)
from scripts import (
    run_response_rehearsal as study,
)


def verify(root: Path, tasks: tuple, reuse: Path | None) -> tuple:
    """Verify every fold choice and its training complement before scoring."""
    manifest = sealed_read(root / "plan.json")
    lock = sealed_read(root / "locked.json")
    if lock["plan"] != manifest["artifact_sha256"] or lock["plan"] != content_hash(
        study.plan(tasks, reuse, protected=manifest["policy"].get("protected", False))
    ):
        raise ValueError("Study input or implementation changed")
    choices = {}
    for name, case in manifest["construction"]["cases"].items():
        for fold, omit in case["splits"].items():
            label = f"{name}/{fold}"
            folder = root / label
            choice = sealed_read(folder / "choice.json")
            coverage = sealed_read(folder / "coverage.json")
            _, _, data = study.engine._input(name, omit)
            if (
                lock["choices"].get(label) != choice["artifact_sha256"]
                or choice["plan"] != lock["plan"]
                or coverage["plan"] != lock["plan"]
                or coverage["input"] != data
                or choice["coverage"] != coverage["artifact_sha256"]
                or choice["omitted"] != omit
                or (choice["model"] is None) != (choice["route"] == "abstain")
            ):
                raise ValueError("Unbound fit or omitted schedule")
            choices[label] = choice
    if choices.keys() != lock["choices"].keys():
        raise ValueError("Unexpected fold")
    return manifest, lock, choices


def _evaluate(task: str, choice: dict, rows: dict) -> dict:
    model = choice["model"]
    omitted = choice["omitted"]
    if not model:
        return {
            "review": None,
            "rows": [
                {"event": n, "status": "abstained", "route": "abstain"} for n in omitted
            ],
        }
    _, train, data = study.engine._input(task, omitted)
    predicted = study.engine.integrated_forecast.predict(
        model, [study.engine.integrated_forecast.inputs(r) for r in train]
    )
    packet = study.engine.intake.public.PUBLIC / data["release"]
    checks = review.audit(packet, model["contract"], model["spec"], model["fit"], train)
    scores = (
        joint_forecast_score.score_fold(model, [rows[k] for k in omitted])
        if omitted
        else []
    )
    for r in scores:
        r["route"] = choice["route"]
        if r["status"] == "forecast":
            r["misses"] = fitting_features._points(
                r | {"trajectory_id": r["event"]}, model["fit"]["scales"]
            )
    result = {"review": checks, "rows": scores}
    if not omitted and choice.get("recovered"):
        # Keep absolute training levels separate from the omitted-event panel.
        result["training_levels"] = [
            {
                "event": r["trajectory_id"],
                "time": r["time"],
                "observed": r["targets"],
                "predicted": pred,
            }
            for r, pred in zip(train, predicted, strict=True)
        ]
    return result


def _conditional(choice: dict, name: str, train: list, data: dict) -> dict:
    """Export restricted solutions for numerical diagnosis, never for scoring."""
    winners = {}
    if not any(
        a.get("passed")
        for t in choice.get("trials", {}).values()
        for a in t.get("arms", [])
    ):
        return winners
    source = study.engine.intake.public.PUBLIC / data["release"]
    prompt = (source / "proposer_prompt.txt").read_text()
    _, contract = study.engine.prose_reader.incumbent(prompt, train)
    for parent, trial in choice["trials"].items():
        for arm in trial.get("arms", []):
            if not arm.get("passed"):
                continue
            saved = arm["starts"][arm["best"]]
            spec = arm["spec"]
            support = study.response_trials.fitting.analyze_support(
                contract, spec, train
            )
            engine = study.response_trials.fitting._Engine(
                contract,
                spec,
                train,
                support,
                study.engine._policy(
                    study.base.POLICY["parents"], study.base.POLICY["calls"]
                )["seed"],
            )
            engine.set_resolution(study.response_trials.POLICY["steps"][-1])
            outcome = study.response_trials._replay(
                engine, saved["shot"]["parameters"], trial["pair"]
            )
            if not outcome or saved["trace"] != outcome["trace"]:
                raise ValueError("Changed restricted response")
            report = outcome["report"]
            if report["nmse"] != saved["nmse"] or report["reasons"]:
                raise ValueError("Changed restricted forecast")
            winners[f"{parent}-{arm['name']}"] = {
                "status": "diagnostic_only",
                "task": name,
                "origin": choice["artifact_sha256"],
                "data": data,
                "parent_numerical_agreement": trial["parent_agreement"],
                "contract": contract,
                "spec": spec,
                "fit": report["fit"],
                "nmse": saved["nmse"],
                "review": review.audit(source, contract, spec, report["fit"], train),
                "curves": report["curves"],
            }
    return winners


def score(
    root: Path, reuse: Path | None = None, tasks: tuple = study.base.TASKS
) -> dict:
    """A complete panel gets a score. Partial means are descriptive only."""
    manifest, lock, choices = verify(root, tasks, reuse)
    code = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (forecast_decision, joint_forecast_score, review, review.prior)
        ),
    ]
    bind = sealed_write(
        root / "evaluation/plan.json",
        {
            "lock": lock["artifact_sha256"],
            "implementation": {p.name: content_hash(p.read_text()) for p in code},
        },
    )
    cases = {}
    for name, case in manifest["construction"]["cases"].items():
        _, train, data = study.engine._input(name, [])
        if data != case["data"]:
            raise ValueError("Wrong public training release")
        rows = {r["trajectory_id"]: r for r in train}
        folds, events = {}, []
        for fold in case["splits"]:
            choice = choices[f"{name}/{fold}"]
            record = sealed_write(
                root / "evaluation" / name / f"{fold}.json",
                {
                    "study": bind["artifact_sha256"],
                    "choice": choice["artifact_sha256"],
                    **_evaluate(name, choice, rows),
                },
            )
            events.extend(record["rows"])
            folds[fold] = {
                "evaluation": record["artifact_sha256"],
                "review": (record["review"] or {}).get("status"),
                "route": choice["route"],
                "reason": choice.get("reason"),
                "omitted": choice["omitted"],
            }
        if sorted(rows) != sorted(r["event"] for r in events):
            raise ValueError("Each event must be scored exactly once")
        cv = forecast_decision.summarize(
            events,
            folds["full"]["route"] != "abstain",
            limit=manifest["policy"]["limit"],
        )
        cases[name] = {
            "decision": cv,
            "folds": folds,
            "excursion_misses": sum(bool(r.get("misses")) for r in events),
        }
        candidates = _conditional(choices[f"{name}/full"], name, train, data)
        if candidates:
            output = sealed_write(
                root / "diagnostics" / f"{name}.json",
                {"evaluation": bind["artifact_sha256"], "candidates": candidates},
            )
            cases[name]["diagnostics"] = output["artifact_sha256"]
    return sealed_write(
        root / "assessment.json",
        {"evaluation": bind["artifact_sha256"], "training_only": True, "cases": cases},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    with _lock(args.root):
        result = score(args.root, args.reuse)
        for name, c in result["cases"].items():
            print(name, c["decision"])
        print(result["artifact_sha256"])
