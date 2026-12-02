"""Compare fast meal and sustained glucose stimulation in small T2 insulin models."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_additive_meal_drive as previous
from scripts import t2_first_response_profile as scores
from scripts import t2_sustained_glucose_drive as engine

primary = previous.primary
DEFAULT = previous.DEFAULT.parent / "t2-sustained-glucose-drive-v1"


def plan_for(source: Path, rows: dict, budget: int) -> dict:
    """Register the drives, historical fitting cohort, budgets and decision rules."""
    plan = previous.plan_for(source, rows, budget)
    modules = [
        Path(__file__),
        Path(previous.__file__),
        Path(scores.__file__),
        Path(engine.__file__),
    ]
    plan["code"].update(
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in modules}
    )
    return plan | {
        "protocol": "t2-sustained-glucose-drive-v1",
        "families": list(engine.FAMILIES),
        "drives": list(engine.DRIVES),
        "equations": {
            f"{family}_{drive}": engine.equations(family, drive)
            for family in engine.FAMILIES
            for drive in engine.DRIVES
        },
        "fit_only": (
            "All arms start at paired primary coefficients and receive identical fit "
            "events, loss and evaluation budgets. Preserve the initial "
            "infusion gain if every fitting event has zero infused insulin."
        ),
        "selection": plan["selection"]
        | {
            "profile": (
                "At 1/4, 1/2, 3/4 and the end of the first meal window, insulin's rise "
                "from onset must match within max(5 pmol/L, 10% of the first rise). "
                "Match the first-window peak magnitude and time (10 minutes). "
                "Compare earliest maxima, including boundaries. Report ties. "
                "All requirements must hold on every selection meal."
            )
        },
    }


def predict(arm: str, ep: dict, row: dict, *, substeps: int | None = None) -> dict:
    """Forecast access is limited to registered inputs and two observed initials."""
    if arm == primary.OLD:
        return primary.predict(arm, ep, row)
    return engine.predict(ep, primary.prior.seq.forecast_inputs(row), substeps=substeps)


def eligibility(groups: dict, parent: dict) -> dict:
    """Apply all prior and first-window criteria to each selection fold."""
    earlier = previous.eligibility(groups, parent)
    p = groups["all"]["first_profile"]
    passed = p["all_passed"] == p["applicable"] == earlier["meal_events"] > 0
    return earlier | {
        "prior_criteria": earlier["all_criteria"],
        "first_profile": passed,
        "assessed_gates_pass": earlier["assessed_gates_pass"] and passed,
        "all_criteria": earlier["all_criteria"] and passed,
    }


def fit_fold(fold: str, *, root: Path, source: Path, rows: dict, plan: dict) -> dict:
    """Fit all drives from paired starts and seal selection decisions."""
    split = plan["panels"][fold]
    src = sealed_read(source / "decisions" / f"{fold}.json")
    old = sealed_read(source / "parents" / f"{fold}.json")
    if (
        src["artifact_sha256"] != plan["primary_choices"]["decisions"][fold]
        or src["plan"] != plan["primary_plan"]
        or old["artifact_sha256"] != src["endpoints"][primary.OLD]
        or sorted(old["value"]["parent"]["fit_ids"]) != split["fit_ids"]
        or any(src[k] != v for k, v in split.items())
    ):
        raise ValueError("Primary fold or reference changed")
    fits = {primary.OLD: old}
    warm = {}
    var = src["variances"]
    fitting = [rows[i] for i in split["fit_ids"]]
    budget = plan["fit_budget_per_endpoint"]
    for family in plan["families"]:
        start = sealed_read(source / "fits" / fold / f"{family}.json")
        model = start["value"]
        if (
            start["artifact_sha256"] != src["endpoints"][family]
            or model["family"] != family
            or sorted(model["fit_ids"]) != split["fit_ids"]
        ):
            raise ValueError("Primary starting coefficients differ")
        for drive in plan["drives"]:
            arm = f"{family}_{drive}"
            warm[arm] = start["artifact_sha256"]
            rec = primary.prior.cached(
                root / "fits" / fold / f"{arm}.json",
                {
                    "plan": plan["artifact_sha256"],
                    "start": warm[arm],
                    "fold": fold,
                    "arm": arm,
                },
                lambda model=model, drive=drive: engine.fit(
                    model, fitting, drive, budget=budget
                ),
            )
            ep = rec["value"]
            if (
                sorted(ep["fit_ids"]) != split["fit_ids"]
                or ep["budget"] != budget
                or not 0 < ep["nfev"] <= budget
                or (ep["family"], ep["drive"]) != (family, drive)
            ):
                raise ValueError("Endpoint belongs to a different fit")
            fits[arm] = rec
    head = {
        **split,
        "fold": fold,
        "variances": var,
        "warm_starts": warm,
        "plan": plan["artifact_sha256"],
        "endpoints": {a: v["artifact_sha256"] for a, v in fits.items()},
        "cost": {
            a: {k: fits[a]["value"][k] for k in ("nfev", "budget", "status")}
            for a in warm
        },
    }
    dest = root / "decisions" / f"{fold}.json"
    if dest.exists():
        record = sealed_read(dest)
        if any(record[k] != v for k, v in head.items()):
            raise ValueError("Decision provenance changed")
        return record
    evidence = {
        role: {
            a: scores.summarize(
                rows,
                {
                    i: scores.measure(rows[i], predict(a, rec["value"], rows[i]), var)
                    for i in split[f"{role}_ids"]
                },
            )
            for a, rec in fits.items()
        }
        for role in ("fit", "selection")
    }
    selected = evidence["selection"]
    checks = {a: eligibility(g, selected[primary.OLD]) for a, g in selected.items()}
    return sealed_write(
        dest,
        head
        | evidence
        | {
            "eligibility": checks,
            "retained": [a for a in warm if checks[a]["all_criteria"]],
        },
    )


def assess(
    root: Path, source: Path, decisions: dict, choices: dict, rows: dict
) -> dict:
    """Save omitted forecasts once after every held assessment is locked."""
    if sealed_read(root / "choices.json") != choices or choices["decisions"] != {
        f: d["artifact_sha256"] for f, d in decisions.items()
    }:
        raise ValueError("Incomplete decision lock")
    events = {}
    for fold, d in decisions.items():
        models = {}
        for arm, signature in d["endpoints"].items():
            path = (
                source / "parents" / f"{fold}.json"
                if arm == primary.OLD
                else root / "fits" / fold / f"{arm}.json"
            )
            rec = sealed_read(path)
            if rec["artifact_sha256"] != signature:
                raise ValueError("Fit changed after selection")
            models[arm] = rec["value"]
            events.setdefault(arm, {})
        for i in d["assessment_ids"]:

            def forecast(row=rows[i], models=models, d=d, fold=fold):
                curves = {
                    a: {k: v.tolist() for k, v in predict(a, ep, row).items()}
                    for a, ep in models.items()
                }
                return {
                    "time": row["time"],
                    "fold": fold,
                    "inputs": row["inputs"],
                    "observed": row["targets"],
                    "predictions": curves,
                    "metrics": {
                        a: scores.measure(row, y, d["variances"])
                        for a, y in curves.items()
                    },
                }

            rec = primary.prior.cached(
                root / "curves" / "omitted" / f"{i}.json",
                {"choices": choices["artifact_sha256"], "event": i, "fold": fold},
                forecast,
            )
            for a, score in rec["value"]["metrics"].items():
                if i in events[a]:
                    raise ValueError("Repeated assessment schedule")
                events[a][i] = score
    if not events or any(set(ev) != set(rows) for ev in events.values()):
        raise ValueError("Incomplete assessment")
    return {a: scores.summarize(rows, e) for a, e in events.items()}


def run(
    root: Path, source: Path = primary.DEFAULT, *, budget: int = 1200, workers: int = 4
) -> dict:
    """Run or resume each comparison with identical event roles and budgets."""
    if type(budget) is not int or budget < 1 or not 1 <= workers <= 4:
        raise ValueError("Require positive fit budget and 1-4 workers")
    rows = primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", plan_for(source, rows, budget))
    folds = list(plan["panels"])
    fn = partial(fit_fold, source=source, root=root, plan=plan, rows=rows)
    if workers == 1:
        decisions = {f: fn(f) for f in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            decisions = dict(zip(folds, pool.map(fn, folds), strict=True))
    lock = sealed_write(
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
            "choices": lock["artifact_sha256"],
            "plan": plan["artifact_sha256"],
            "decisions": decisions,
            "omitted": assess(root, source, decisions, lock, rows),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=primary.DEFAULT)
    parser.add_argument("--budget", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, args.source, budget=args.budget, workers=args.workers)
    print(
        json.dumps(
            {
                "summary": str(args.output / "summary.json"),
                "sha256": result["artifact_sha256"],
                "retained": {f: d["retained"] for f, d in result["decisions"].items()},
            },
            indent=2,
        )
    )
