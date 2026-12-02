"""Test split peaks and recovery in the five-state T2 ODE."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_conditional_insulin_fit as old
from scripts import t2_peak_recovery_fit as engine
from scripts.t2_meal_shape_audit import ABSOLUTE_INSULIN, RISE_FRACTION

DEFAULT = old.DEFAULT.parent / "t2-peak-recovery-fit-v1"
PROTOCOL = "t2-peak-recovery-fit-v1"


def make_plan(source: Path, reference: Path, rows: dict, budget: int) -> dict:
    """Verify both ancestor experiments, their code and the training partitions."""
    parent = sealed_read(source / "plan.json")
    choices = sealed_read(source / "choices.json")
    baseline, reference_choices = old.source_plan(reference, rows)
    if (
        parent["protocol"] != "t2-conditional-insulin-fit-v1"
        or parent["training_sha256"] != content_sha256(rows)
        or parent["panels"] != old.prior.primary.prior.panels(set(rows))
        or choices["plan"] != parent["artifact_sha256"]
        or set(choices["decisions"]) != set(parent["panels"])
        or parent["prior_plan"] != baseline["artifact_sha256"]
        or parent["prior_decisions"] != reference_choices["decisions"]
    ):
        raise ValueError(
            "Conditional insulin fit or reference does not match this training set"
        )
    code = baseline["code"] | parent["code"]
    for name, expected in code.items():
        if (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"Ancestor implementation changed: {name}")
    for file in (Path(__file__), Path(engine.__file__)):
        code[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return {
        "protocol": PROTOCOL,
        "parent_plan": parent["artifact_sha256"],
        "parent_decisions": choices["decisions"],
        "reference_decisions": reference_choices["decisions"],
        "training_sha256": parent["training_sha256"],
        "panels": parent["panels"],
        "sources": list(engine.SOURCES),
        "starts": list(engine.STARTS),
        "modes": list(engine.MODES),
        "budget_per_start": budget,
        "code": code,
        "selection": (
            "Choose restarts using fitting evidence. Freeze all folds "
            "before assessing omitted events."
        ),
    }


def recovery_details(
    metrics: dict, row: dict, insulin, signal: str
) -> tuple[dict, dict]:
    """Check actual peak heights, the terminal level and change over the final hour."""
    score = old.details(metrics, signal)
    peaks = metrics.get("prominent_peaks", {})
    true_times, pred_times = peaks.get("observed", []), peaks.get("forecast", [])
    t, truth = row["time"], row["targets"]["I"]
    true_levels = np.interp(true_times, t, truth)
    pred_levels = np.interp(pred_times, t, insulin)
    errors = (
        (pred_levels - true_levels).tolist()
        if len(pred_times) == len(true_times)
        else []
    )
    end, late = metrics["end_level_error"], metrics["late_change_error"]
    observed = {
        "meal_count": metrics["meal_count"],
        "peaks": true_times if peaks else None,
        "peak_heights": true_levels.tolist(),
        "lag_min": (metrics["paired_peaks"]["observed"] or {}).get("lag_min"),
        "first_rise": (metrics["first_meal"] or {}).get("observed_rise"),
        "end_level": float(truth[-1]),
        "late_change": metrics["observed"].get("late_change"),
    }
    height_pass = recovery_pass = joint = tolerance = None
    if metrics["meal_count"]:
        onset = metrics["first_meal"]["onset"]
        tolerance = max(
            ABSOLUTE_INSULIN, RISE_FRACTION * (max(truth) - np.interp(onset, t, truth))
        )
        height_pass = len(pred_times) == len(true_times) and all(
            abs(e) <= tolerance for e in errors
        )
        recovery_pass = (
            late is not None
            and abs(end) <= ABSOLUTE_INSULIN
            and abs(late) <= ABSOLUTE_INSULIN
        )
        # A missing observed interior dominant peak leaves that comparison unassessed.
        joint = (
            bool(
                score["peak_pass"]
                and height_pass
                and recovery_pass
                and score["joint_timing"]
            )
            if metrics["paired_peaks"]["applicable"]
            else None
        )
    return observed, score | {
        "peak_heights": pred_levels.tolist(),
        "peak_height_errors": errors,
        "height_tolerance": tolerance,
        "height_pass": height_pass,
        "end_level_error": end,
        "recovery_pass": recovery_pass,
        "peak_recovery_pass": joint,
    }


def evaluate(models: dict, row: dict, variances: dict) -> tuple:
    """Score every vector with simulated and recorded glucose."""
    scores, curves, autonomous = {}, {}, {}
    observed = None
    for name, ep in models.items():
        scores[name], curves[name] = {}, {}
        for signal in engine.SOURCES:
            pred = engine.predict(ep, row, signal)
            metrics = old.prior.scores.measure(row, pred, variances)
            observed, scores[name][signal] = recovery_details(
                metrics, row, pred["I"], signal
            )
            curves[name][signal] = pred["I"].tolist()
            if signal == "simulated":
                autonomous[name] = metrics
    return {"scores": scores, "observed": observed}, curves, autonomous


def read_winner(folder: Path, fold: str, arm: str, start: str, digest: str) -> dict:
    rec = sealed_read(folder / "fits" / fold / f"{arm}-{start}.json")
    if rec["artifact_sha256"] != digest:
        raise ValueError(f"Frozen fit changed: {fold}/{arm}")
    return rec["value"]


def selection_models(source: Path, fold: str, plan: dict) -> tuple[dict, dict]:
    decision = sealed_read(source / "decisions" / f"{fold}.json")
    if (
        decision["artifact_sha256"] != plan["parent_decisions"][fold]
        or decision["plan"] != plan["parent_plan"]
        or any(decision[k] != v for k, v in plan["panels"][fold].items())
        or set(decision["winners"]) != set(engine.SOURCES)
    ):
        raise ValueError("Source-specific parents do not match the registered fold")
    models = {
        signal + "_parent": read_winner(
            source, fold, signal, start, decision["chosen_sha256"][signal]
        )
        for signal, start in decision["winners"].items()
    }
    return decision, models


def fit_fold(
    fold: str, *, root: Path, source: Path, reference: Path, plan: dict, rows: dict
) -> dict:
    """Fit the matched arms and apply the original selection criteria."""
    split, budget = plan["panels"][fold], plan["budget_per_start"]
    parent, models = selection_models(source, fold, plan)
    var = parent["variances"]
    baseline = sealed_read(reference / "decisions" / f"{fold}.json")
    if baseline["artifact_sha256"] != plan["reference_decisions"][fold]:
        raise ValueError("Selection reference changed")
    fit_rows = [rows[i] for i in split["fit_ids"]]
    winners, signatures, starts = {}, {}, {}
    for signal in engine.SOURCES:
        ep = models[signal + "_parent"]
        for mode in engine.MODES:
            arm = f"{signal}_{mode}"
            trials = {}
            for start in engine.STARTS:
                trials[start] = old.cached(
                    root / "fits" / fold / f"{arm}-{start}.json",
                    {
                        "plan": plan["artifact_sha256"],
                        "parent": parent["chosen_sha256"][signal],
                        "fold": fold,
                        "signal": signal,
                        "mode": mode,
                        "start": start,
                    },
                    partial(
                        engine.fit,
                        ep,
                        fit_rows,
                        signal,
                        mode,
                        start=start,
                        budget=budget,
                    ),
                )
                fit = trials[start]["value"]
                if (
                    sorted(fit["fit_ids"]) != split["fit_ids"]
                    or fit["budget"] != budget
                    or not 0 < fit["nfev"] <= budget
                    or fit["fit_source"] != signal
                    or fit["recovery_mode"] != mode
                    or fit["recovery_start"] != start
                ):
                    raise ValueError("Mismatched fit receipt")
            win = winners[arm] = min(
                engine.STARTS, key=lambda k: engine.selection_key(trials[k]["value"])
            )
            starts[arm] = {
                k: {
                    key: v["value"][key]
                    for key in (
                        "objective",
                        "start_objective",
                        "archived_objective",
                        "nfev",
                        "status",
                        "rank",
                    )
                }
                for k, v in trials.items()
            }
            signatures[arm] = trials[win]["artifact_sha256"]
            models[arm] = trials[win]["value"]
    evidence, metrics = {}, {arm: {} for arm in models}
    for role in ("fit", "selection"):
        evidence[role] = {}
        for event in split[role + "_ids"]:
            obs, _, forecasts = evaluate(models, rows[event], var)
            evidence[role][event] = obs
            if role == "selection":
                for arm, score in forecasts.items():
                    metrics[arm][event] = score
    gates = {
        arm: old.prior.previous.eligibility(
            old.prior.scores.summarize(rows, values),
            baseline["selection"][old.prior.primary.OLD],
        )
        for arm, values in metrics.items()
    }
    return sealed_write(
        root / "decisions" / f"{fold}.json",
        {
            "fold": fold,
            **split,
            "plan": plan["artifact_sha256"],
            "chosen_sha256": signatures,
            "parents": parent["chosen_sha256"],
            "winners": winners,
            "starts": starts,
            "variances": var,
            "events": evidence,
            "acceptance": gates,
        },
    )


def run(
    root: Path,
    source: Path = old.DEFAULT,
    reference: Path = old.prior.DEFAULT,
    *,
    budget: int = old.BUDGET,
    workers: int = 4,
) -> dict:
    """Freeze each fit and all choices before assessing omitted schedules."""
    if type(budget) is not int or budget < 2 or workers not in (1, 2, 3, 4):
        raise ValueError("Require at least two evaluations per start and 1-4 workers")
    rows = old.prior.primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", make_plan(source, reference, rows, budget))
    fit = partial(
        fit_fold, root=root, source=source, reference=reference, plan=plan, rows=rows
    )
    folds = list(plan["panels"])
    if workers == 1:
        decisions = {fold: fit(fold) for fold in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            decisions = dict(zip(folds, pool.map(fit, folds), strict=True))
    choices = sealed_write(
        root / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {f: d["artifact_sha256"] for f, d in decisions.items()},
        },
    )
    events = {
        role: {f: d["events"][role] for f, d in decisions.items()}
        for role in ("fit", "selection")
    }
    events["omitted"] = {}
    for fold, d in decisions.items():
        _, models = selection_models(source, fold, plan)
        for arm, start in d["winners"].items():
            models[arm] = read_winner(root, fold, arm, start, d["chosen_sha256"][arm])
        events["omitted"][fold] = {}
        for i in d["assessment_ids"]:
            event, insulin, _ = evaluate(models, rows[i], d["variances"])
            events["omitted"][fold][i] = event
            sealed_write(
                root / "curves" / f"{i}.json",
                {
                    "event": i,
                    "fold": fold,
                    "choices": choices["artifact_sha256"],
                    "time": rows[i]["time"],
                    "inputs": rows[i]["inputs"],
                    "observed": rows[i]["targets"],
                    "insulin": insulin,
                },
            )
    if sorted(i for items in events["omitted"].values() for i in items) != sorted(rows):
        raise ValueError(
            "Omitted schedules must cover the training events exactly once"
        )
    ode = old.prior.engine.base.ode
    groups = {
        i: "infusion"
        if any(row["inputs"][ode.INFUSION])
        else "meal_only"
        if any(row["inputs"][ode.MEAL])
        else "no_meal"
        for i, row in rows.items()
    }
    return sealed_write(
        root / "summary.json",
        {
            "protocol": PROTOCOL,
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "decisions": {
                f: {k: v for k, v in d.items() if k != "events"}
                for f, d in decisions.items()
            },
            "events": events,
            "groups": groups,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=old.DEFAULT)
    parser.add_argument("--reference", type=Path, default=old.prior.DEFAULT)
    parser.add_argument("--budget", type=int, default=old.BUDGET)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(
            args.output,
            args.source,
            args.reference,
            budget=args.budget,
            workers=args.workers,
        )
    print(result["artifact_sha256"])
