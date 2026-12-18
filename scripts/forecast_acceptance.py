"""Replay a frozen search with one extra action, a forecast carrying a warning.

This experiment cannot authorize deployment or change an earlier decision.
Only a parent blocked by a recurring feature error may enter the additional
comparison. Look at omitted observations only after all choices are sealed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import integrated_forecast as forecast
from autoformalism.research import joint_construction
from autoformalism.staged_topology import content_hash
from scripts import run_joint_rehearsal as study
from scripts import score_joint_rehearsal as original

ROOT = Path("output/forecast-acceptance-20261217")
POLICY = {
    "protocol": "forecast-warning-replay-1",
    "trigger": "no_eligible_fit",
    "scope": "only original parents after exhausting the frozen revision round",
    "warning": "repeated same-sign feature error",
    "ranking": ["nmse", "parameters", "id"],
    "references": ["initial value", "training affine dynamics"],
    "diagnostic": "previous observed value (one step only)",
    "forecast_review": study.POLICY["forecast"],
    "training_only": True,
}


def _eligible(entry: dict) -> bool:
    """Never waive convergence, input coverage or a failed revision safeguard."""
    return (
        entry["action"] == "review_equations"
        and entry["admission"] == ["review_equations"]
        and entry["reasons"] == [POLICY["warning"]]
        and entry["numerical_agreement"]
    )


def _parent(folder: Path, entry: dict, spec: dict) -> dict:
    """Recover the actual fitted vector, excluding declined continuations."""
    label = entry["id"]
    first = sealed_read(folder / "fits" / f"{label}.json")["result"]
    retry = sealed_read(folder / "recovery" / f"{label}.json")["result"]
    if (
        content_hash(spec) != entry["spec_sha256"]
        or content_hash(first) != entry["original_sha256"]
        or content_hash(retry) != entry["recovery_sha256"]
        or retry["parent_sha256"] != entry["original_sha256"]
    ):
        raise ValueError("Changed model, fit or retry")
    fitted = retry["result"] if retry["status"] == "recovered" else first
    if (
        fitted["decision"]["action"] != entry["action"]
        or fitted["decision"]["reasons"] != entry["reasons"]
        or not fitted["decision"].get("persistent")
        or fitted["nmse"] != entry["nmse"]
        or len(spec["formula"]["parameters"]) != entry["parameters"]
    ):
        raise ValueError("Inconsistent feature warning or ranking inputs")
    return fitted


def check(responses: dict, spec: dict, train: list, fitted: dict) -> list[str]:
    """Evaluate downstream checks using a local copy. Retain all original evidence."""
    action = fitted["decision"]
    if (
        action["action"] != "review_equations"
        or action["reasons"] != [POLICY["warning"]]
        or not action.get("persistent")
    ):
        raise ValueError("Expected a recurring feature warning")
    # Bypass only the early dispatch on action. The terminal report still
    # includes any additional loss, public constraint or contrast failures.
    probe = fitted | {"decision": action | {"action": "retain"}}
    failures = forecast.admit(responses["original"], train, spec, probe)
    return failures or joint_construction.check(responses, spec, train, fitted)


def _alternatives(folder: Path, decision: dict, train: list) -> tuple[list, list]:
    """The parent's position binds its ID to the locked original shortlist."""
    intake = sealed_read(folder / "intake.json")
    roster = sealed_read(folder / "roster.json")
    menu = sealed_read(folder / "menu.json")
    if (
        decision["menu"] != menu["artifact_sha256"]
        or decision["intake"] != intake["artifact_sha256"]
        or roster["upstream"] != decision["intake"]
        or menu["roster"] != content_hash([decision["intake"], roster["result"]])
    ):
        raise ValueError("Changed parent shortlist")
    responses = joint_construction.requests(intake["contract"], train, intake["screen"])
    if responses["required"] != decision["required_effects"]:
        raise ValueError("Different response obligations")
    options, audit = [], []
    for i, (branch, spec) in enumerate(
        zip(decision["branches"], roster["result"]["candidates"], strict=True)
    ):
        entry = branch["parent"]
        if entry["id"] != f"p{i:02d}" or branch["eligible"] is not None:
            raise ValueError("Expected original abstention")
        if not _eligible(entry):
            continue
        fitted = _parent(folder, entry, spec)
        failures = check(responses, spec, train, fitted)
        audit.append(
            {
                "id": entry["id"],
                "failures": failures,
                "warnings": fitted["decision"]["persistent"],
                "training_nmse": entry["nmse"],
            }
        )
        if not failures:
            rank = tuple(entry[k] for k in POLICY["ranking"])
            options.append((rank, spec, fitted))
    return options, audit


def choose(folder: Path, decision: dict, train: list) -> dict:
    """Select inside a fitting complement. Preserve any original selection."""
    if decision["status"] == "selected":
        model = sealed_read(folder / "model.json")
        if model["artifact_sha256"] != decision["model"]:
            raise ValueError("Original selection changed")
        return {"route": "original", "model": model}
    refusal = {"route": "abstain", "reason": decision["reason"], "model": None}
    if decision["reason"] != POLICY["trigger"] or not any(
        _eligible(b["parent"]) for b in decision.get("branches", [])
    ):
        return refusal
    options, audit = _alternatives(folder, decision, train)
    if not options:
        return refusal | {"checked": audit}
    (_, _, label), spec, fitted = min(options, key=lambda x: x[0])
    inputs = [forecast.inputs(e) for e in train]
    model = {
        "id": label,
        "spec": spec,
        "fit": fitted["fit"],
        "contract": sealed_read(folder / "intake.json")["contract"],
        "layout": {k: sorted(v) for k, v in inputs[0].items() if k != "time"},
        "status": "selected",
        "diagnostic_only": True,
        "source_decision": decision["artifact_sha256"],
    }
    if fitted.get("guarded"):
        model["guarded"] = True
    model["artifact_sha256"] = content_hash(model)
    if forecast.predict(model, inputs) != [c["predicted"] for c in fitted["curves"]]:
        raise ValueError("Initial-only replay failed")
    return {"route": "warning", "checked": audit, "model": model}


def lock_choices(source: Path, root: Path, tasks: tuple = study.TASKS) -> dict:
    """Only fitting subsets and the original training run enter the decision."""
    from scripts import forecast_references as reference

    digest, packets = original._verify(source, tasks)
    plan = sealed_write(
        root / "plan.json",
        {
            "original": digest,
            "tasks": list(tasks),
            "policy": POLICY,
            "code": [
                content_hash(p.read_text())
                for p in (
                    Path(__file__),
                    Path(reference.__file__),
                    Path(original.__file__),
                )
            ],
        },
    )
    keys = {}
    for name, folds in packets.items():
        for fold, item in folds.items():
            directory = source / name / fold
            omitted = item["omitted"]
            _, train, info = study.engine._input(name, omitted)
            if info != sealed_read(directory / "plan.json")["input"]:
                raise ValueError("Training observations changed")
            path = root / "choices" / name / f"{fold}.json"
            pin = {
                "protocol": plan["artifact_sha256"],
                "omitted": omitted,
                "decision": item["decision"]["artifact_sha256"],
            }
            if path.exists():
                outcome = sealed_read(path)
                if any(outcome[k] != v for k, v in pin.items()):
                    raise ValueError("Stale forecast choices")
            else:
                choice = choose(directory, item["decision"], train)
                baseline = None
                if omitted and choice["model"]:
                    try:
                        baseline = reference.fit(train)
                    except ValueError as exc:
                        baseline = {"unavailable": str(exc)}
                outcome = sealed_write(path, pin | choice | {"reference": baseline})
            keys[f"{name}/{fold}"] = outcome["artifact_sha256"]
    return sealed_write(
        root / "locked.json", {"plan": plan["artifact_sha256"], "choices": keys}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=study.ROOT)
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    with _lock(args.root):
        print(lock_choices(args.source, args.root)["artifact_sha256"])
