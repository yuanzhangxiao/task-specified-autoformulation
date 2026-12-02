"""Compare two five-state meal responses on the 16 public T2 training events."""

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
from scripts import run_t2_paired_peak_delays as primary
from scripts import t2_additive_meal_drive as fit_engine
from scripts import t2_first_meal_scores as scores
from scripts import t2_peak_order_continuation as peak_order

DEFAULT = primary.DEFAULT.parent / "t2-additive-meal-drive-v1"
BUDGET = 1200


def eligibility(groups: dict, reference: dict) -> dict:
    """Require every registered selection check before retaining a hypothesis."""
    old = primary.eligibility(groups, reference)
    first = groups["all"]["first_meal"]
    fasting = groups["all"]["fasting"]
    first_ok = (
        first["applicable"] == old["meal_events"] > 0
        and first["matched"] == first["applicable"]
    )
    fasting_status = "unassessed"
    if fasting["event_count"]:
        fasting_status = "failed" if fasting["last_hour_rmse_failures"] else "passed"
    return old | {
        "original_criteria": old["all_criteria"],
        "first_meal_rise": first_ok,
        "fasting_guard": fasting_status,
        "assessed_gates_pass": bool(
            old["all_criteria"] and first_ok and fasting_status != "failed"
        ),
        "all_criteria": bool(
            old["all_criteria"] and first_ok and fasting_status == "passed"
        ),
    }


def plan_for(source: Path, rows: dict, budget: int) -> dict:
    """Register the two-by-two comparison against the sealed historical folds."""
    previous = sealed_read(source / "plan.json")
    choices = sealed_read(source / "choices.json")
    panels = primary.prior.panels(set(rows))
    if (
        previous["training_sha256"] != content_sha256(rows)
        or previous["panels"] != panels
        or previous["code"] != primary._code_identity()
        or choices["plan"] != previous["artifact_sha256"]
        or set(choices["decisions"]) != set(panels)
    ):
        raise ValueError("Archived primary inputs or partitions differ")
    sources = [
        Path(__file__),
        *(Path(m.__file__) for m in (fit_engine, scores, peak_order)),
    ]
    return {
        "protocol": "t2-additive-meal-drive-v1",
        "training_sha256": previous["training_sha256"],
        "primary_plan": previous["artifact_sha256"],
        "primary_choices": choices,
        "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "panels": panels,
        "families": list(fit_engine.FAMILIES),
        "drives": list(fit_engine.DRIVES),
        "equations": {
            f"{f}_{d}": fit_engine.equations(f, d)
            for f in fit_engine.FAMILIES
            for d in fit_engine.DRIVES
        },
        "fit_budget_per_endpoint": budget,
        "selection": {
            "primary_requirements": previous["selection"],
            "first_rise": (
                "Every meal event. Maximum insulin from first onset through 120 min, "
                "next onset or horizon, minus onset insulin. Absolute tolerance "
                "max(5 pmol/L, 10% of observed rise)."
            ),
            "fasting_guard": (
                "Every no-meal/no-infusion event must have insulin RMSE <=5 pmol/L "
                "over its final 60 minutes. Without a fasting event the check is "
                "unassessed and full retention is unavailable."
            ),
            "reference": (
                "Fixed archived pulse-free parent in each fold. "
                "Retain each eligible candidate independently."
            ),
            "primary_omitted_group": (
                "Meals without infusion. Also report meal with infusion and no meals. "
                "Report events with a first 30 g meal separately."
            ),
        },
        "same_budget_same_objective_paired_start": True,
        "official_validation_accessed": False,
        "test_accessed": False,
    }


def _predict(arm: str, model: dict, row: dict) -> dict:
    if arm == primary.OLD:
        return primary.predict(arm, model, row)
    return fit_engine.predict(model, primary.prior.seq.forecast_inputs(row))


def _scores(models: dict, rows: dict, ids: list[str], variances: dict) -> dict:
    return {
        name: scores.summarize(
            rows,
            {
                i: scores.measure(rows[i], _predict(name, m, rows[i]), variances)
                for i in ids
            },
        )
        for name, m in models.items()
    }


def fit_panel(key: str, *, root: Path, source: Path, plan: dict, rows: dict) -> tuple:
    """Match starts within each family and lock its selection decision."""
    split = plan["panels"][key]
    src = sealed_read(source / "decisions" / f"{key}.json")
    old = sealed_read(source / "parents" / f"{key}.json")
    if (
        src["plan"] != plan["primary_plan"]
        or src["artifact_sha256"] != plan["primary_choices"]["decisions"][key]
        or old["artifact_sha256"] != src["endpoints"][primary.OLD]
        or any(src[k] != v for k, v in split.items())
        or sorted(old["value"]["parent"]["fit_ids"]) != split["fit_ids"]
    ):
        raise ValueError(f"Incorrect archived fold or reference: {key}")
    models = {primary.OLD: old["value"]}
    endpoints = {primary.OLD: old["artifact_sha256"]}
    warm_starts, cost = {}, {primary.OLD: {"budget": 0, "nfev": 0}}
    fit_rows = [rows[i] for i in split["fit_ids"]]
    budget = plan["fit_budget_per_endpoint"]
    for family in plan["families"]:
        start = sealed_read(source / "fits" / key / f"{family}.json")
        model = start["value"]
        if (
            start["artifact_sha256"] != src["endpoints"][family]
            or model["family"] != family
            or sorted(model["fit_ids"]) != split["fit_ids"]
        ):
            raise ValueError(f"Incorrect paired start for {key}/{family}")
        for drive in plan["drives"]:
            arm = f"{family}_{drive}"
            warm_starts[arm] = start["artifact_sha256"]
            inputs = {
                "plan": plan["artifact_sha256"],
                "fold": key,
                "family": family,
                "drive": drive,
                "warm_start": warm_starts[arm],
            }
            rec = primary.prior.cached(
                root / "fits" / key / f"{arm}.json",
                inputs,
                lambda model=model, drive=drive: fit_engine.fit(
                    model, fit_rows, drive, budget=budget
                ),
            )
            ep = rec["value"]
            if (
                ep["family"] != family
                or ep["drive"] != drive
                or sorted(ep["fit_ids"]) != split["fit_ids"]
                or ep["budget"] != budget
                or not 0 < ep["nfev"] <= budget
            ):
                raise ValueError(f"Incorrect fit identity or allowance: {key}/{arm}")
            models[arm], endpoints[arm] = ep, rec["artifact_sha256"]
            cost[arm] = {k: ep[k] for k in ("budget", "nfev", "status")}
    header = {
        "plan": plan["artifact_sha256"],
        "fold": key,
        **split,
        "endpoints": endpoints,
        "warm_starts": warm_starts,
        "cost": cost,
        "variances": src["variances"],
    }
    path = root / "decisions" / f"{key}.json"
    if path.exists():
        decision = sealed_read(path)
        if any(decision[k] != v for k, v in header.items()):
            raise ValueError(f"Selection provenance differs: {key}")
        return models, decision
    by_role = {
        role: _scores(models, rows, split[f"{role}_ids"], src["variances"])
        for role in ("fit", "selection")
    }
    selected = by_role["selection"]
    checks = {
        arm: eligibility(groups, selected[primary.OLD])
        for arm, groups in selected.items()
    }
    return models, sealed_write(
        path,
        header
        | by_role
        | {
            "eligibility": checks,
            "retained": [arm for arm in warm_starts if checks[arm]["all_criteria"]],
        },
    )


def assess(root: Path, results: dict, choices: dict, rows: dict) -> dict:
    """Score the omitted forecasts after all selection decisions are sealed."""
    registered = sealed_read(root / "choices.json")
    if registered != choices or choices["decisions"] != {
        fold: d["artifact_sha256"] for fold, (_, d) in results.items()
    }:
        raise ValueError("Cannot assess before all registered decisions are fixed")
    events = {arm: {} for arm in next(iter(results.values()))[0]}
    for fold, (models, decision) in results.items():
        for i in decision["assessment_ids"]:
            if i in events[primary.OLD]:
                raise ValueError(f"Repeated omitted event: {i}")
            row = rows[i]

            def make(row=row, models=models, decision=decision, fold=fold):
                forecasts = {
                    arm: {
                        key: np.asarray(values).tolist()
                        for key, values in _predict(arm, m, row).items()
                    }
                    for arm, m in models.items()
                }
                return {
                    "fold": fold,
                    "time": row["time"],
                    "inputs": row["inputs"],
                    "observed": row["targets"],
                    "predictions": forecasts,
                    "metrics": {
                        arm: scores.measure(row, y, decision["variances"])
                        for arm, y in forecasts.items()
                    },
                }

            record = primary.prior.cached(
                root / "curves" / "omitted" / f"{i}.json",
                {"choices": choices["artifact_sha256"], "fold": fold, "event": i},
                make,
            )
            for arm in events:
                events[arm][i] = record["value"]["metrics"][arm]
    if set(events[primary.OLD]) != set(rows):
        raise ValueError("Missing omitted events")
    return {arm: scores.summarize(rows, e) for arm, e in events.items()}


def run(
    root: Path,
    source: Path = primary.DEFAULT,
    *,
    budget: int = BUDGET,
    workers: int = 4,
) -> dict:
    """Resume a registered campaign and return the sealed cross-validated results."""
    if not 1 <= workers <= 4 or budget < 1:
        raise ValueError("Expected a positive fit budget and 1-4 workers")
    rows = primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", plan_for(source, rows, budget))
    folds = list(plan["panels"])
    fit = partial(fit_panel, root=root, source=source, plan=plan, rows=rows)
    if workers == 1:
        results = {f: fit(f) for f in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(folds, pool.map(fit, folds), strict=True))
    decisions = {f: d for f, (_, d) in results.items()}
    choices = sealed_write(
        root / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {f: d["artifact_sha256"] for f, d in decisions.items()},
        },
    )
    return sealed_write(
        root / "summary.json",
        {
            "protocol": plan["protocol"],
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "omitted": assess(root, results, choices, rows),
            "decisions": decisions,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=primary.DEFAULT)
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
                "summary": str(args.output / "summary.json"),
                "sha256": summary["artifact_sha256"],
                "retained": {f: d["retained"] for f, d in summary["decisions"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
