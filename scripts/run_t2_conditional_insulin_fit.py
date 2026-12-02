"""Diagnose the routed T2 insulin equation with known or simulated glucose."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_peak_revision as prior
from scripts import t2_conditional_insulin_fit as engine

DEFAULT = prior.DEFAULT.parent / "t2-conditional-insulin-fit-v1"
ARM = "secretion_routed"
BUDGET = 1200
cached = prior.primary.prior.cached


def source_plan(source: Path, rows: dict) -> tuple[dict, dict]:
    """Identify the training data, partitions, decisions and exact equations."""
    old = sealed_read(source / "plan.json")
    choices = sealed_read(source / "choices.json")
    if (
        old["protocol"] != "t2-meal-peak-revision-v1"
        or content_sha256(rows) != old["training_sha256"]
        or prior.primary.prior.panels(set(rows)) != old["panels"]
        or choices["plan"] != old["artifact_sha256"]
        or set(choices["decisions"]) != set(old["panels"])
    ):
        raise ValueError("Prior training inputs or choices changed")
    for name, digest in old["code"].items():
        if (
            hashlib.sha256(
                Path(prior.__file__).with_name(name).read_bytes()
            ).hexdigest()
            != digest
        ):
            raise ValueError(f"Prior equation or implementation changed: {name}")
    return old, choices


def parent_for(source: Path, fold: str, decision_hash: str, split: dict) -> tuple:
    """Resolve an archived routed-secretion fit using only its signed fold identity."""
    decision = sealed_read(source / "decisions" / f"{fold}.json")
    rec = sealed_read(source / "fits" / fold / f"{ARM}.json")
    if (
        decision["artifact_sha256"] != decision_hash
        or decision["endpoints"][ARM] != rec["artifact_sha256"]
        or any(decision[k] != v for k, v in split.items())
        or sorted(rec["value"]["fit_ids"]) != split["fit_ids"]
        or (rec["value"]["family"], rec["value"]["mode"]) != ("secretion", "routed")
    ):
        raise ValueError("Prior fit or fitting events disagree")
    return decision, rec


def choose(starts: dict) -> str:
    """Choose a restart solely from its fitting objective, preserving tie order."""
    return min(engine.STARTS, key=lambda k: starts[k]["objective"])


def details(m: dict, signal: str) -> dict:
    """Report insulin peak shape and distinguish autonomous three-target NMSE."""
    return {
        "peaks": m["prominent_peaks"]["forecast"] if m["meal_count"] else None,
        "peak_pass": m["all_prominent_peaks"],
        "insulin_nmse": m["target_nmse"]["I"],
        "rmse": m["insulin_rmse"],
        "lag_min": m["paired_peaks"]["forecast"]["lag_min"]
        if m["meal_count"]
        else None,
        "joint_timing": m["paired_peaks"]["all_within_10"],
        "first_rise": m["first_meal"]["predicted_rise"] if m["meal_count"] else None,
        "first_profile": m["first_profile"]["all_passed"] if m["meal_count"] else None,
        "late_change_error": m["late_change_error"],
        "full_nmse": m["nmse"] if signal == "simulated" else None,
    }


def evaluate(models: dict, row: dict, variances: dict) -> tuple:
    """Compare every frozen vector under both inputs on the same event."""
    event = {"scores": {}}
    insulin, autonomous = {}, {}
    for name, ep in models.items():
        insulin[name], event["scores"][name] = {}, {}
        for signal in engine.SOURCES:
            y = engine.predict(ep, row, signal)
            m = prior.scores.measure(row, y, variances)
            event["scores"][name][signal] = details(m, signal)
            insulin[name][signal] = y["I"].tolist()
            if signal == "simulated":
                autonomous[name] = m
    baseline = autonomous["archived"]
    event["observed"] = {
        "peaks": baseline["prominent_peaks"]["observed"]
        if baseline["meal_count"]
        else None,
        "lag_min": baseline["paired_peaks"]["observed"]["lag_min"]
        if baseline["meal_count"]
        else None,
        "first_rise": baseline["first_meal"]["observed_rise"]
        if baseline["meal_count"]
        else None,
        "meal_count": baseline["meal_count"],
    }
    return event, insulin, autonomous


def fit_fold(fold: str, *, root: Path, source: Path, plan: dict, rows: dict) -> dict:
    """Fit three independent starting vectors per condition and freeze their choices."""
    split = plan["panels"][fold]
    old, rec = parent_for(source, fold, plan["prior_decisions"][fold], split)
    ep, var = rec["value"], old["variances"]
    models, winners, starts, signatures = {"archived": ep}, {}, {}, {}
    fit_rows = [rows[i] for i in split["fit_ids"]]
    for signal in engine.SOURCES:
        starts[signal] = {}
        receipts = {}
        for start in engine.STARTS:
            path = root / "fits" / fold / f"{signal}-{start}.json"
            receipts[start] = cached(
                path,
                {
                    "plan": plan["artifact_sha256"],
                    "fold": fold,
                    "source": signal,
                    "start": start,
                    "parent": rec["artifact_sha256"],
                },
                lambda start=start, signal=signal: engine.fit(
                    ep, fit_rows, signal, budget=plan["budget_per_start"], start=start
                ),
            )
            fit = receipts[start]["value"]
            if (
                fit["fit_ids"] != split["fit_ids"]
                or fit["fit_start"] != start
                or fit["fit_source"] != signal
                or fit["budget"] != plan["budget_per_start"]
                or not 0 < fit["nfev"] <= fit["budget"]
            ):
                raise ValueError("Mismatched insulin-only fit receipt")
            starts[signal][start] = {
                k: fit[k]
                for k in (
                    "objective",
                    "start_objective",
                    "archived_objective",
                    "status",
                    "nfev",
                    "solver_status",
                    "solver_optimality",
                    "free_parameters",
                )
            }
        winner = winners[signal] = choose(starts[signal])
        signatures[signal] = receipts[winner]["artifact_sha256"]
        models[signal] = receipts[winner]["value"]
    evidence, checks = {}, {name: {} for name in models}
    for role in ("fit", "selection"):
        evidence[role] = {}
        for i in split[f"{role}_ids"]:
            event, _, auto = evaluate(models, rows[i], var)
            evidence[role][i] = event
            if role == "selection":
                for name, metric in auto.items():
                    checks[name][i] = metric
    acceptance = {
        name: prior.previous.eligibility(
            prior.scores.summarize(rows, metrics), old["selection"][prior.primary.OLD]
        )
        for name, metrics in checks.items()
    }
    return sealed_write(
        root / "decisions" / f"{fold}.json",
        {
            "fold": fold,
            **split,
            "parent": rec["artifact_sha256"],
            "plan": plan["artifact_sha256"],
            "winners": winners,
            "starts": starts,
            "chosen_sha256": signatures,
            "variances": var,
            "events": evidence,
            "acceptance": acceptance,
        },
    )


def run(
    root: Path, source: Path = prior.DEFAULT, *, budget: int = BUDGET, workers: int = 4
) -> dict:
    """Run once per starting vector and assess omitted events after all choices lock."""
    if type(budget) is not int or budget < 2 or workers not in (1, 2, 3, 4):
        raise ValueError("Require at least two evaluations per start and 1-4 workers")
    rows = prior.primary.prior.base.load_rows()
    old, original = source_plan(source, rows)
    modules = (Path(__file__), Path(engine.__file__), Path(engine.diagnostic.__file__))
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "t2-conditional-insulin-fit-v1",
            "prior_plan": old["artifact_sha256"],
            "prior_decisions": original["decisions"],
            "panels": old["panels"],
            "training_sha256": old["training_sha256"],
            "budget_per_start": budget,
            "sources": list(engine.SOURCES),
            "starts": list(engine.STARTS),
            "selection": (
                "Lowest fitting loss per fold and glucose source. "
                "Assess acceptance using autonomous forecasts."
            ),
            "code": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules
            },
        },
    )
    fit = partial(fit_fold, root=root, source=source, plan=plan, rows=rows)
    folds = list(plan["panels"])
    if workers == 1:
        decisions = {f: fit(f) for f in folds}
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
        parent = sealed_read(source / "fits" / fold / f"{ARM}.json")
        if parent["artifact_sha256"] != d["parent"]:
            raise ValueError("Frozen parent changed")
        models = {"archived": parent["value"]}
        for signal, start in d["winners"].items():
            receipt = sealed_read(root / "fits" / fold / f"{signal}-{start}.json")
            if receipt["artifact_sha256"] != d["chosen_sha256"][signal]:
                raise ValueError("Frozen winner changed")
            models[signal] = receipt["value"]
        events["omitted"][fold] = {}
        for i in d["assessment_ids"]:
            row = rows[i]
            event, insulin, _ = evaluate(models, row, d["variances"])
            events["omitted"][fold][i] = event
            sealed_write(
                root / "curves" / f"{i}.json",
                {
                    "event": i,
                    "fold": fold,
                    "choices": choices["artifact_sha256"],
                    "time": row["time"],
                    "inputs": row["inputs"],
                    "observed": row["targets"],
                    "insulin": insulin,
                },
            )
    if sorted(i for by_id in events["omitted"].values() for i in by_id) != sorted(rows):
        raise ValueError("Omitted schedules must cover the training set once")
    names = prior.engine.base.ode
    groups = {
        i: "infusion"
        if any(r["inputs"][names.INFUSION])
        else "meal_only"
        if any(r["inputs"][names.MEAL])
        else "no_meal"
        for i, r in rows.items()
    }
    return sealed_write(
        root / "summary.json",
        {
            "protocol": plan["protocol"],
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
    parser.add_argument("--source", type=Path, default=prior.DEFAULT)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, args.source, budget=args.budget, workers=args.workers)
    print(result["artifact_sha256"])
