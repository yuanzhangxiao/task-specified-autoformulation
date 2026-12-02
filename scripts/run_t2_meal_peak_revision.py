"""Run four matched continuations of the small meal-plus-glucose ODE per delay."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_sustained_glucose_drive as previous
from scripts import t2_meal_peak_revision as engine

primary = previous.primary
scores = previous.scores
DEFAULT = previous.DEFAULT.parent / "t2-meal-peak-revision-v1"


def plan_for(source: Path, rows: dict, budget: int) -> dict:
    """Verify prior decisions and freeze the new paired comparisons."""
    parent = sealed_read(source / "plan.json")
    choices = sealed_read(source / "choices.json")
    panels = primary.prior.panels(set(rows))
    if (
        parent["protocol"] != "t2-sustained-glucose-drive-v1"
        or parent["panels"] != panels
        or parent["training_sha256"] != content_sha256(rows)
        or choices["plan"] != parent["artifact_sha256"]
        or set(choices["decisions"]) != set(panels)
    ):
        raise ValueError("Training events or parent decisions changed")
    directory = Path(__file__).parent
    code = dict(parent["code"])
    for filename, expected in code.items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Parent implementation changed: {filename}")
    for path in (Path(__file__), Path(engine.__file__)):
        code[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "protocol": "t2-meal-peak-revision-v1",
        "training_sha256": parent["training_sha256"],
        "source_plan": parent["artifact_sha256"],
        "source_choices": choices,
        "panels": panels,
        "families": parent["families"],
        "modes": list(engine.MODES),
        "fit_budget_per_endpoint": budget,
        "start": "Each family starts from its archived combined fit for this fold.",
        "equations": {
            f"{family}_{mode}": engine.equations(family, mode)
            for family in parent["families"]
            for mode in engine.MODES
        },
        "selection": parent["selection"],
        "code": code,
        "official_validation_accessed": False,
        "test_accessed": False,
    }


def predict(arm: str, ep: dict, row: dict, *, substeps: int | None = None) -> dict:
    """Restrict the solver to the supplied inputs and the available initial values."""
    if arm != f"{ep['family']}_{ep['mode']}":
        raise ValueError("Endpoint does not match the requested hypothesis")
    inputs = primary.prior.seq.forecast_inputs(row)
    return engine.predict(ep, inputs, substeps=substeps)


def fit_fold(fold: str, *, root: Path, source: Path, plan: dict, rows: dict) -> dict:
    """Fit every arm to the same eight events; seal its four-event selection result."""
    split = plan["panels"][fold]
    src = sealed_read(source / "decisions" / f"{fold}.json")
    if (
        src["artifact_sha256"] != plan["source_choices"]["decisions"][fold]
        or src["plan"] != plan["source_plan"]
        or any(src[k] != v for k, v in split.items())
    ):
        raise ValueError("Prior fold changed")
    budget = plan["fit_budget_per_endpoint"]
    fitting = [rows[i] for i in split["fit_ids"]]
    fits, starts = {}, {}
    for family in plan["families"]:
        name = f"{family}_combined"
        parent = sealed_read(source / "fits" / fold / f"{name}.json")
        ep = parent["value"]
        if (
            parent["artifact_sha256"] != src["endpoints"][name]
            or sorted(ep["fit_ids"]) != split["fit_ids"]
            or (ep["drive"], ep["family"]) != ("combined", family)
        ):
            raise ValueError("Parent coefficients or fitting cohort changed")
        for mode in plan["modes"]:
            arm = f"{family}_{mode}"
            starts[arm] = parent["artifact_sha256"]
            rec = primary.prior.cached(
                root / "fits" / fold / f"{arm}.json",
                {
                    "plan": plan["artifact_sha256"],
                    "start": starts[arm],
                    "arm": arm,
                    "fold": fold,
                },
                lambda ep=ep, mode=mode: engine.fit(ep, fitting, mode, budget=budget),
            )
            model = rec["value"]
            if (
                sorted(model["fit_ids"]) != split["fit_ids"]
                or (model["family"], model["mode"], model["drive"])
                != (family, mode, "combined")
                or model["budget"] != budget
                or not 0 < model["nfev"] <= budget
            ):
                raise ValueError("Fit receipt disagrees with the plan")
            fits[arm] = rec
    head = {
        **split,
        "fold": fold,
        "variances": src["variances"],
        "warm_starts": starts,
        "plan": plan["artifact_sha256"],
        "endpoints": {a: r["artifact_sha256"] for a, r in fits.items()},
        "cost": {
            a: {k: r["value"][k] for k in ("budget", "nfev", "status")}
            for a, r in fits.items()
        },
    }
    path = root / "decisions" / f"{fold}.json"
    if path.exists():
        saved = sealed_read(path)
        if any(saved[k] != v for k, v in head.items()):
            raise ValueError("Selection receipt changed")
        return saved
    evidence = {}
    for role in ("fit", "selection"):
        evidence[role] = {primary.OLD: src[role][primary.OLD]}
        for arm, rec in fits.items():
            metrics = {
                i: scores.measure(
                    rows[i], predict(arm, rec["value"], rows[i]), src["variances"]
                )
                for i in split[f"{role}_ids"]
            }
            evidence[role][arm] = scores.summarize(rows, metrics)
    selection = evidence["selection"]
    checks = {
        a: previous.eligibility(selection[a], selection[primary.OLD]) for a in fits
    }
    return sealed_write(
        path,
        head
        | evidence
        | {
            "eligibility": checks,
            "retained": [a for a, c in checks.items() if c["all_criteria"]],
        },
    )


def assess(root: Path, decisions: dict, choices: dict, rows: dict) -> dict:
    """Score the omitted schedules after verifying the full set of locked decisions."""
    if sealed_read(root / "choices.json") != choices or choices["decisions"] != {
        f: d["artifact_sha256"] for f, d in decisions.items()
    }:
        raise ValueError("Incomplete selection lock")
    events = {}
    for fold, d in decisions.items():
        models = {}
        for arm, signature in d["endpoints"].items():
            rec = sealed_read(root / "fits" / fold / f"{arm}.json")
            if rec["artifact_sha256"] != signature:
                raise ValueError("Endpoint changed after selection")
            models[arm] = rec["value"]
            events.setdefault(arm, {})
        for i in d["assessment_ids"]:

            def forecast(row=rows[i], models=models, fold=fold, var=d["variances"]):
                curves = {
                    a: {k: v.tolist() for k, v in predict(a, ep, row).items()}
                    for a, ep in models.items()
                }
                return {
                    "time": row["time"],
                    "inputs": row["inputs"],
                    "fold": fold,
                    "observed": row["targets"],
                    "predictions": curves,
                    "metrics": {
                        a: scores.measure(row, pred, var) for a, pred in curves.items()
                    },
                }

            rec = primary.prior.cached(
                root / "curves" / "omitted" / f"{i}.json",
                {"choices": choices["artifact_sha256"], "event": i, "fold": fold},
                forecast,
            )
            for a, metric in rec["value"]["metrics"].items():
                if i in events[a]:
                    raise ValueError("Duplicate omitted schedule")
                events[a][i] = metric
    if not events or any(set(ev) != set(rows) for ev in events.values()):
        raise ValueError("Incomplete omitted schedule coverage")
    return {a: scores.summarize(rows, ev) for a, ev in events.items()}


def run(
    root: Path, source: Path = previous.DEFAULT, *, budget: int = 1200, workers: int = 4
) -> dict:
    """Resume matching endpoints only, and lock every selection before assessment."""
    if type(budget) is not int or budget < 1 or not 1 <= workers <= 4:
        raise ValueError("Require a positive fitting budget and 1-4 workers")
    rows = primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", plan_for(source, rows, budget))
    folds = list(plan["panels"])
    fit = partial(fit_fold, source=source, root=root, plan=plan, rows=rows)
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
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "protocol": plan["protocol"],
            "decisions": decisions,
            "omitted": assess(root, decisions, choices, rows),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=previous.DEFAULT)
    parser.add_argument("--budget", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, args.source, budget=args.budget, workers=args.workers)
    print(json.dumps({k: d["retained"] for k, d in result["decisions"].items()}))
