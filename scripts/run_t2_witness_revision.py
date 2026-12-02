"""Compare fixed and expandable equation families using the same T2 training folds."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_revision as grammar
from autoformalism.research import witness_selection as policy
from scripts import run_t2_saturating_meal as last
from scripts import t2_witness_revision as engine

prior = last.prior
DEFAULT = last.DEFAULT.parent / "t2-witness-revision-v1"
PROTOCOL = "t2-witness-revision-v1"
GUARDS = (
    "joint_timing",
    "peak_pass",
    "height_pass",
    "first_profile",
    "recovery_pass",
    "peak_recovery_pass",
)


def make_plan(rows: dict, budget: int, width: int) -> dict:
    """Freeze ancestor identities, evidence and model complexity before forecasting."""
    plan = prior.make_plan(last.SOURCE, last.REFERENCE, rows, budget)
    files = [Path(m.__file__) for m in (engine, grammar, policy, last, engine.shape)]
    return plan | {
        "protocol": PROTOCOL,
        "width": width,
        "budget_per_fit": budget,
        "policies": ["fixed", "expanded"],
        "sources": ["simulated"],
        "starts": ["profile"],
        "modes": ["witness"],
        "selection": "Protect every passing selection feature and joint qualification. "
        "Among improvements with nonincreasing curve and peak discrepancy, prefer "
        "lower peak discrepancy, then lower mean three-target NMSE, then simplicity.",
        "code": plan["code"]
        | {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [*files, Path(__file__)]
        },
        "official_validation_accessed": False,
        "test_accessed": False,
    }


def score(ep: dict, row: dict, variance: dict, factor: int = 1):
    """Measure the same established checks and the discrepancy used to seek an edit."""
    y = engine.predict(ep, row, substeps=factor * ep["reference"]["substeps"])
    m = prior.old.prior.scores.measure(row, y, variance)
    observed, detail = prior.recovery_details(m, row, y["I"], "simulated")
    detail.update(
        target_nmse=m["target_nmse"],
        witness=engine.witness(row, y["I"]),
        checks=m["checks"],
        fasting=m["fasting"],
    )
    return y, m, observed, detail


def selection_evidence(
    models: dict,
    rows: dict,
    ids: list,
    variance: dict,
    reference: dict,
    *,
    factor: int = 1,
) -> dict:
    evidence = {}
    for arm, ep in models.items():
        details, metrics, guards, losses = {}, {}, {}, []
        for i in ids:
            _, metrics[i], _, d = score(ep, rows[i], variance, factor)
            details[i] = d
            if d["witness"] is not None:
                losses.append(d["witness"]["loss"])
                for match in d["witness"]["matches"]:
                    key = f"{i}/peak@{match['observed']['time']}"
                    for feature in ("mistimed", "height", "shallow"):
                        guards[f"{key}/{feature}"] = (
                            match["predicted"] is not None
                            and feature not in match["issues"]
                        )
            if d["fasting"] is not None:
                guards[f"{i}/fasting"] = (
                    d["fasting"]["last_hour_insulin_rmse"] <= prior.ABSOLUTE_INSULIN
                )
            for key in GUARDS:
                if d[key] is not None:
                    guards[f"{i}/{key}"] = bool(d[key])
            for key, value in d["checks"].items():
                if value is not None:
                    guards[f"{i}/check/{key}"] = bool(value)
        legacy = last.selection_scores(metrics, details, rows, reference)
        guards["qualified"] = legacy["qualified"]
        evidence[arm] = {
            "witness_loss": float(np.mean(losses)) if losses else None,
            "curve_loss": legacy["full_nmse"],
            "added_parameters": int(arm not in ("parent", "linear")),
            "protected": guards,
            "legacy": legacy,
        }
    return evidence


def fit_fold(fold: str, *, root: Path, plan: dict, rows: dict) -> dict:
    split = plan["panels"][fold]
    parent, models = prior.selection_models(last.SOURCE, fold, plan)
    ep = models["simulated_parent"]
    variance = parent["variances"]
    baseline = sealed_read(last.REFERENCE / "decisions" / f"{fold}.json")
    if baseline["artifact_sha256"] != plan["reference_decisions"][fold]:
        raise ValueError("Selection reference changed")
    reference = baseline["selection"][prior.old.prior.primary.OLD]
    ids = split["fit_ids"]
    fit_rows = [rows[i] for i in ids]
    identity = {
        "plan": plan["artifact_sha256"],
        "parent": parent["chosen_sha256"]["simulated"],
        "fold": fold,
    }
    cached = prior.old.cached
    nomination = cached(
        root / "nominations" / f"{fold}.json",
        identity,
        partial(engine.propose, ep, fit_rows, plan["width"]),
    )
    proposal = nomination["value"]
    if sorted(proposal["fit_ids"]) != ids:
        raise ValueError("Nomination used unexpected events")
    arms = {
        "fixed": ["linear", *proposal["initial_selected"]],
        "expanded": ["linear", *proposal["selected"]],
    }
    endpoints, fits = {"parent": ep}, {}
    for arm in dict.fromkeys([*arms["fixed"], *arms["expanded"]]):
        rec = cached(
            root / "fits" / fold / f"{arm}.json",
            identity | {"arm": arm},
            partial(
                engine.fit,
                ep,
                fit_rows,
                proposal["candidates"][arm],
                budget=plan["budget_per_fit"],
            ),
        )
        val = rec["value"]
        if (
            sorted(val["fit_ids"]) != ids
            or val["revision_id"] != arm
            or val["budget"] != plan["budget_per_fit"]
            or not 0 < val["nfev"] <= val["budget"]
        ):
            raise ValueError("Fit receipt does not match plan")
        endpoints[arm] = val
        fits[arm] = {
            k: val[k] for k in ("rank", "objective", "nfev", "status", "strength")
        }
        fits[arm]["artifact_sha256"] = rec["artifact_sha256"]
    evidence, decisions = {}, {}
    for label, factor in (("primary", 1), ("fine", 4)):
        evidence[label] = selection_evidence(
            endpoints, rows, split["selection_ids"], variance, reference, factor=factor
        )
        decisions[label] = {
            k: policy.select(evidence[label], choices, incumbent="parent")
            for k, choices in arms.items()
        }
    return sealed_write(
        root / "decisions" / f"{fold}.json",
        identity
        | split
        | {
            "fits": fits,
            "nomination": nomination["artifact_sha256"],
            "arms": arms,
            "evidence": evidence,
            "decisions": decisions,
            "variances": variance,
        },
    )


def run(
    root: Path, budget: int = last.BUDGET, width: int = 2, workers: int = 4
) -> dict:
    """Lock all choices before replaying all omitted training events once per policy."""
    if (
        any(type(k) is not int for k in (budget, width, workers))
        or budget < 2
        or width < 1
        or not 1 <= workers <= 4
    ):
        raise ValueError("Specify a positive width, budget >= 2 and 1 to 4 workers")
    rows = prior.old.prior.primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", make_plan(rows, budget, width))
    fit = partial(fit_fold, root=root, plan=plan, rows=rows)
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
    results, grid = {}, {}
    for fold, d in decisions.items():
        _, parents = prior.selection_models(last.SOURCE, fold, plan)
        eps = {"parent": parents["simulated_parent"]}
        for arm, metadata in d["fits"].items():
            rec = sealed_read(root / "fits" / fold / f"{arm}.json")
            if rec["artifact_sha256"] != metadata["artifact_sha256"]:
                raise ValueError("Fit receipt changed after selection")
            eps[arm] = rec["value"]
        for i in d["assessment_ids"]:
            if i in results or i in d["fit_ids"] or i in d["selection_ids"]:
                raise ValueError("Overlapping training partitions")
            row = rows[i]
            results[i] = event = {"fold": fold, "scores": {}}
            curves = {}
            for arm, ep in eps.items():
                y, _, obs, detail = score(ep, row, d["variances"])
                _, _, _, fine = score(ep, row, d["variances"], 4)
                curves[arm] = {k: v.tolist() for k, v in y.items()}
                event["observed"], event["scores"][arm] = obs, detail
                changes = {
                    k: [detail[k], fine[k]] for k in GUARDS if detail[k] != fine[k]
                }
                if changes:
                    grid[f"{i}/{arm}"] = changes
            sealed_write(
                root / "curves" / f"{i}.json",
                {
                    "event": i,
                    "choices": choices["artifact_sha256"],
                    "time": row["time"],
                    "observed": row["targets"],
                    "inputs": row["inputs"],
                    "predicted": curves,
                },
            )
    if set(results) != set(rows):
        raise ValueError("Incomplete omitted schedules")
    ode = prior.old.prior.engine.base.ode
    groups = {
        i: "infusion"
        if any(r["inputs"][ode.INFUSION])
        else "meal_only"
        if any(r["inputs"][ode.MEAL])
        else "no_meal"
        for i, r in rows.items()
    }
    return sealed_write(
        root / "summary.json",
        {
            "protocol": PROTOCOL,
            "choices": choices["artifact_sha256"],
            "groups": groups,
            "events": results,
            "grid_changed_checks": grid,
            "test_accessed": False,
            "official_validation_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--budget", type=int, default=last.BUDGET)
    parser.add_argument("--width", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, args.budget, args.width, args.workers)
    print(result["artifact_sha256"])
