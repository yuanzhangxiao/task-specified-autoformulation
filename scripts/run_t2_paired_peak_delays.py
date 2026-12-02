"""Compare small absorption and secretion delays using only T2 training schedules."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_history_revision as prior
from scripts import t2_paired_peak_delay_fits as fits
from scripts import t2_paired_peak_scores as scores

DEFAULT = prior.DEFAULT.parent / "t2-paired-peak-delays-v1"
BUDGET = 1200
OLD = "archived_parent"
HYPOTHESES = ("absorption", "secretion")
ARMS = (OLD, "control", "appearance_control", *HYPOTHESES)
GUARD_RATIO = 1.10


def eligibility(candidate: dict, parent: dict) -> dict:
    """Check every eligible meal independently, including meal plus infusion."""
    group = candidate["all"]
    pair = group["paired_peaks"]
    informative = pair["applicable"]
    timing = informative > 0 and pair["all_within_10"] == informative
    complete = group["meal_events"] > 0 and (
        len(group["complete_with_peaks"]) == group["meal_events"]
    )
    guard = [
        key
        for key, value in group["target_nmse"].items()
        if value > GUARD_RATIO * parent["all"]["target_nmse"][key] + 1e-12
    ]
    return {
        "informative_meals": informative,
        "meal_events": group["meal_events"],
        "timing_only": timing,
        "insulin_checklist": complete,
        "guard_failures": guard,
        "timing_and_guard": timing and not guard,
        "all_criteria": timing and complete and not guard,
    }


def _code_identity() -> dict:
    """Bind the runner, fit, score, and underlying forecast and scoring modules."""
    modules = {
        fits,
        scores,
        prior,
        prior.seq,
        prior.base,
        prior.base.basal,
        prior.base.ode,
        prior.seq.metrics,
        prior.seq.metrics.meal,
        prior.seq.generic,
    }
    paths = {Path(module.__file__) for module in modules} | {Path(__file__)}
    paths |= {
        Path(__file__).with_name(name)
        for name in (
            "run_t2_compact_meal.py",
            "run_t2_meal_curve_guard.py",
            "run_t2_meal_response_capacity.py",
            "t2_meal_shape_audit.py",
            "refit_t2_compact_meal.py",
        )
    }
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def plan_for(rows: dict, source: Path, budget: int) -> dict:
    """Match the archived fit/selection/assessment partitions before fitting."""
    original = sealed_read(source / "plan.json")
    lock = sealed_read(source / "choices.json")
    panels = prior.panels(set(rows))
    if (
        original["training_sha256"] != content_sha256(rows)
        or original["panels"] != panels
        or lock["plan"] != original["artifact_sha256"]
        or tuple(fits.FAMILIES) != ARMS[1:]
    ):
        raise ValueError("Reference cohort, split, or family list differs")
    return {
        "protocol": "t2-paired-peak-delays-v1",
        "training_sha256": content_sha256(rows),
        "original_plan": original["artifact_sha256"],
        "original_choices": lock,
        "code": _code_identity(),
        "panels": panels,
        "arms": list(ARMS),
        "fit_budget_per_family": budget,
        "target_guard_ratio": GUARD_RATIO,
        "selection": (
            "Retain each when all informative meals pass absolute glucose, "
            "absolute insulin and relative timing (10 min each); every meal passes the "
            "existing insulin checklist; each selection target NMSE stays within 10% "
            "of the archived pulse-free parent. Also report timing-only retention."
        ),
        "assessment": (
            "Eight fit and four selection events per fold. Freeze all four decisions "
            "before scoring any of the sixteen omitted events. Ten omitted meal-only "
            "events are primary; report infusion and fasting separately. Also export a "
            "descriptive fit on all 16 events without independent selection."
        ),
        "official_validation_accessed": False,
        "test_accessed": False,
    }


def parent_model(source: Path, key: str, split: dict, plan: dict) -> dict:
    """Read the sealed pulse-free precursor with the exact fit-event membership."""
    decision = sealed_read(source / "decisions" / f"{key}.json")
    receipt = sealed_read(source / "parents" / f"{key}.json")
    reference = receipt["value"]
    if (
        decision["artifact_sha256"] != plan["original_choices"]["decisions"][key]
        or decision["plan"] != plan["original_plan"]
        or receipt["artifact_sha256"] != decision["endpoints"]["parent"]
        or sorted(reference["parent"]["fit_ids"]) != split["fit_ids"]
        or any(decision[k] != v for k, v in split.items())
    ):
        raise ValueError(f"Wrong source model or cohort: {key}")
    return reference | {"choice": None, "calibration": None}


def predict(name: str, model: dict, row: dict) -> dict:
    """Expose complete forcings and the observed time-zero glucose and insulin."""
    permitted = prior.seq.forecast_inputs(row)
    if name == OLD:
        return prior.predict("parent", model, permitted)
    return fits.predict(model, permitted)


def _arm_scores(models: dict, rows: dict, ids: list[str], variances: dict) -> dict:
    """Evaluate a registered cohort using the parent's fitting scales."""
    return {
        name: scores.summarize(
            rows,
            {
                k: scores.measure(rows[k], predict(name, model, rows[k]), variances)
                for k in ids
            },
        )
        for name, model in models.items()
    }


def fit_panel(key: str, *, root: Path, source: Path, rows: dict, plan: dict) -> tuple:
    """Persist each endpoint, then make an independent decision for each family."""
    split = (
        {f"{role}_ids": sorted(rows) for role in ("fit", "selection", "assessment")}
        if key == "full"
        else plan["panels"][key]
    )
    parent = parent_model(source, key, split, plan)
    source_hash = content_sha256(parent)
    identity = {"plan": plan["artifact_sha256"], "source": source_hash, "fold": key}
    original = sealed_write(
        root / "parents" / f"{key}.json",
        {
            "inputs": identity,
            "value": parent,
        },
    )
    models = {OLD: parent}
    endpoints = {OLD: original["artifact_sha256"]}
    fit_rows = [rows[k] for k in split["fit_ids"]]
    budget = plan["fit_budget_per_family"]
    for name in ARMS[1:]:
        record = prior.cached(
            root / "fits" / key / f"{name}.json",
            identity
            | {
                "family": name,
            },
            lambda name=name: fits.fit(parent, fit_rows, name, budget=budget),
        )
        model = record["value"]
        if (
            sorted(model["fit_ids"]) != split["fit_ids"]
            or model["budget"] != budget
            or not 0 < model["nfev"] <= budget
        ):
            raise ValueError(f"Wrong fit cohort or budget for {key}/{name}")
        models[name], endpoints[name] = model, record["artifact_sha256"]
    variances = {k: v**2 for k, v in parent["parent"]["scales"].items()}
    header = identity | split | {"endpoints": endpoints, "variances": variances}
    path = root / "decisions" / f"{key}.json"
    if path.exists():
        decision = sealed_read(path)
        if any(decision[k] != v for k, v in header.items()):
            raise ValueError(f"Selection provenance differs: {key}")
    else:
        fit = _arm_scores(models, rows, split["fit_ids"], variances)
        selection = (
            fit
            if key == "full"
            else _arm_scores(models, rows, split["selection_ids"], variances)
        )
        checks = {n: eligibility(s, selection[OLD]) for n, s in selection.items()}
        decision = sealed_write(
            path,
            header
            | {
                "fit": fit,
                "selection": selection,
                "eligibility": checks,
                "retained_hypotheses": [
                    n for n in HYPOTHESES if checks[n]["all_criteria"]
                ],
                "descriptive": key == "full",
            },
        )
    return models, decision


def assess(root: Path, role: str, results: dict, choices: dict, rows: dict) -> dict:
    """Record paired forecasts and raw peak evidence once per omitted event."""
    events = {name: {} for name in ARMS}
    for fold, (models, decision) in results.items():
        for k in decision["assessment_ids"]:
            if k in events[OLD]:
                raise ValueError("Repeated event in assessment cohort")
            inputs = {"choices": choices["artifact_sha256"], "fold": fold, "event": k}
            row = rows[k]

            def make(row=row, fold=fold, models=models, decision=decision):
                forecasts = {
                    name: {
                        s: np.asarray(y).tolist()
                        for s, y in predict(name, m, row).items()
                    }
                    for name, m in models.items()
                }
                return {
                    "fold": fold,
                    "time": row["time"],
                    "inputs": row["inputs"],
                    "observed": row["targets"],
                    "predictions": forecasts,
                    "metrics": {
                        n: scores.measure(row, p, decision["variances"])
                        for n, p in forecasts.items()
                    },
                }

            rec = prior.cached(root / "curves" / role / f"{k}.json", inputs, make)
            for name in ARMS:
                events[name][k] = rec["value"]["metrics"][name]
    if set(events[OLD]) != set(rows):
        raise ValueError("Expected all training events exactly once")
    return {n: scores.summarize(rows, ev) for n, ev in events.items()}


def run(
    root: Path, source: Path = prior.DEFAULT, *, workers: int = 4, budget: int = BUDGET
) -> dict:
    """Fit each fold independently and seal all decisions before omitted assessment."""
    if not 1 <= workers <= 4 or budget < 1:
        raise ValueError("Expected 1-4 workers and a positive budget")
    rows = prior.base.load_rows()
    plan = sealed_write(root / "plan.json", plan_for(rows, source, budget))
    fit_one = partial(fit_panel, root=root, source=source, rows=rows, plan=plan)
    folds = list(plan["panels"])
    if workers == 1:
        results = {k: fit_one(k) for k in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(folds, pool.map(fit_one, folds), strict=True))
    decisions = {k: d for k, (_, d) in results.items()}
    choices = sealed_write(
        root / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {k: d["artifact_sha256"] for k, d in decisions.items()},
        },
    )
    omitted = assess(root, "omitted", results, choices, rows)
    models, descriptive = fit_one("full")
    full = assess(root, "full", {"full": (models, descriptive)}, descriptive, rows)
    return sealed_write(
        root / "summary.json",
        {
            "protocol": plan["protocol"],
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "decisions": decisions,
            "omitted": omitted,
            "full_descriptive": full,
            "full_models": descriptive["endpoints"],
            "full_fit_criteria": descriptive["eligibility"],
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=prior.DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args()
    with _lock(args.output):
        summary = run(
            args.output, args.source, workers=args.workers, budget=args.budget
        )
    print(
        json.dumps(
            {
                name: g["meal_only"]["paired_peaks"]
                for name, g in summary["omitted"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
