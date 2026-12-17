"""Audit a feature-warning fallback and causal references after sealing all choices."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import discovery_checks, fitting_features
from autoformalism.staged_topology import content_hash
from scripts import forecast_acceptance as experiment
from scripts import forecast_references as reference
from scripts import joint_forecast_score as scoring
from scripts import review_interpreted_routes as independent

study = experiment.study


def _score(row: dict, predicted: dict, scales: dict) -> dict:
    """Audit individual excursion errors with the fitter's own sample criterion."""
    curve = {
        "trajectory_id": row["trajectory_id"],
        "time": row["time"],
        "observed": row["targets"],
        "predicted": predicted,
    }
    nmse, per_target = discovery_checks.error([curve], scales)
    return {
        "nmse": nmse,
        "per_target": per_target,
        "misses": fitting_features._points(curve, scales),
    }


def diagnostics(record: dict, row: dict, choice: dict) -> dict:
    """Allow later target observations only in scores and the one-step diagnostic."""
    scales = choice["model"]["fit"]["scales"]
    if record["status"] != "forecast":
        return record
    check = _score(row, record["predicted"], scales)
    if check["nmse"] != record["nmse"]:
        raise ValueError("Different error on the same forecast")
    previous = reference.one_step_previous(row["targets"])
    result = record | {
        "misses": check["misses"],
        "one_step": _score(row, previous, scales)["nmse"],
        "affine": None,
    }
    if "unavailable" in choice["reference"]:
        return result | {"affine_error": choice["reference"]["unavailable"]}
    try:
        baseline = reference.predict(
            choice["reference"], experiment.forecast.inputs(row)
        )
        result["affine"] = _score(row, baseline, scales) | {"predicted": baseline}
    except (ArithmeticError, ValueError) as exc:
        result["affine_error"] = str(exc)
    return result


def risk(rows: list[dict]) -> dict:
    """Empirical loss of forecasts on a given set of events, with equal weights."""
    if not rows:
        return {}
    if any(r["status"] != "forecast" for r in rows):
        raise ValueError("Require predictions for every event in the comparison")
    result = {
        "count": len(rows),
        "mean": fmean(r["nmse"] for r in rows),
        "worst": max(r["nmse"] for r in rows),
        "one_step": fmean(r["one_step"] for r in rows),
        "persistence": fmean(fmean(r["persistence"].values()) for r in rows),
        "feature_misses": sum(bool(r["misses"]) for r in rows),
        "affine_available": sum(r["affine"] is not None for r in rows),
    }
    if result["affine_available"] == len(rows):
        result.update(
            affine=fmean(r["affine"]["nmse"] for r in rows),
            affine_misses=sum(bool(r["affine"]["misses"]) for r in rows),
            wins=sum(r["nmse"] < r["affine"]["nmse"] for r in rows),
        )
    return result


def summarize(rows: list[dict], full: dict, expected: list[str]) -> dict:
    """An added forecast changes the risk of only its own omitted event."""
    if sorted(r["event"] for r in rows) != sorted(expected):
        raise ValueError("Missing or unexpected omitted events")
    cv = scoring.summarize(rows)
    issued = [r for r in rows if r["status"] == "forecast"]
    extra = [r for r in rows if r["route"] == "warning"]
    reasons = list(cv["reasons"])
    if not full["model"]:
        reasons.append("no_all_training_export")
    return {
        "cv": cv,
        "original_count": sum(r["route"] == "original" for r in issued),
        "full": full["route"],
        "all_issued": risk(issued),
        "additional": risk(extra)
        if all(r["status"] == "forecast" for r in extra)
        else None,
        "reasons": reasons,
        "forecast_checks_pass": not reasons,
    }


def _fold(source: Path, task: str, fold: str, choice: dict, events: dict) -> dict:
    """Replay all selections. Independent rubrics can never select the graph."""
    omitted = choice["omitted"]
    active = choice["model"]
    if active is None:
        return {
            "mechanisms": None,
            "rows": [{"status": "abstained", "event": i} for i in omitted],
        }
    _, train, data = study.engine._input(task, omitted)
    if data != sealed_read(source / task / fold / "plan.json")["input"]:
        raise ValueError("Wrong fitting complement")
    audit = independent.audit(
        study.engine.intake.public.PUBLIC / data["release"],
        active["contract"],
        active["spec"],
        active["fit"],
        train,
    )
    if not omitted:
        return {"mechanisms": audit, "rows": []}
    raw = scoring.score_fold(active, [events[i] for i in omitted])
    if choice["route"] == "original":
        prior = sealed_read(source / "evaluation" / task / f"{fold}.json")
        if prior["decision"] != choice["decision"] or raw != prior["predictions"]:
            raise ValueError("Original forecasts changed")
    return {
        "mechanisms": audit,
        "rows": [diagnostics(r, events[r["event"]], choice) for r in raw],
    }


def run(source: Path, root: Path, tasks: tuple = study.TASKS) -> dict:
    """Resume sealed fold scores. Attach each analysis to the original training run."""
    lock = experiment.lock_choices(source, root, tasks)
    code = {
        p.name: content_hash(p.read_text())
        for p in (Path(__file__), Path(scoring.__file__), Path(independent.__file__))
    }
    pin = sealed_write(
        root / "audit.json", {"choices": lock["artifact_sha256"], "code": code}
    )
    results = {}
    for task in tasks:
        _, complete, identity = study.engine._input(task, [])
        events = {e["trajectory_id"]: e for e in complete}
        if identity != sealed_read(source / task / "full" / "plan.json")["input"]:
            raise ValueError("Training data changed")
        details, rows = {}, []
        full = None
        for fold, omitted in study.splits(list(events)).items():
            choice = sealed_read(root / "choices" / task / f"{fold}.json")
            if (
                choice["artifact_sha256"] != lock["choices"][f"{task}/{fold}"]
                or choice["omitted"] != omitted
            ):
                raise ValueError("Changed fold model or omitted events")
            if not omitted:
                full = choice
            path = root / "diagnostics" / task / f"{fold}.json"
            if path.exists():
                output = sealed_read(path)
                if (
                    output["audit"] != pin["artifact_sha256"]
                    or output["choice"] != choice["artifact_sha256"]
                ):
                    raise ValueError("Stale scores")
            else:
                output = sealed_write(
                    path,
                    {
                        "audit": pin["artifact_sha256"],
                        "choice": choice["artifact_sha256"],
                        **_fold(source, task, fold, choice, events),
                    },
                )
            review = output["mechanisms"]
            details[fold] = {
                "artifact": output["artifact_sha256"],
                "route": choice["route"],
                "id": choice["model"]["id"] if choice["model"] else None,
                "mechanisms": review["status"] if review else None,
            }
            rows.extend(
                r | {"route": choice["route"], "fold": fold} for r in output["rows"]
            )
        if full is None:
            raise ValueError("Missing full-training fit")
        results[task] = summarize(rows, full, list(events)) | {"folds": details}
    return sealed_write(
        root / "summary.json", {"audit": pin["artifact_sha256"], "cases": results}
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=study.ROOT)
    cli.add_argument("--root", type=Path, default=experiment.ROOT)
    args = cli.parse_args()
    with _lock(args.root):
        report = run(args.source, args.root)
    for k, v in report["cases"].items():
        print(k, v["full"], v["all_issued"], v["additional"])
    print(report["artifact_sha256"])
