"""Continue the frozen small T2 equations with and without a peak-order loss."""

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
from scripts import t2_peak_order_continuation as fit_engine

DEFAULT = primary.DEFAULT.parent / "t2-paired-peak-order-v1"
POLICIES = ("primary", "continued", "peak_order")
BUDGET = 600


def plan_for(source: Path, rows: dict) -> dict:
    """Bind the exploratory continuation to the original decisions and code."""
    old, choices = (
        sealed_read(source / f"{name}.json") for name in ("plan", "choices")
    )
    panels = primary.prior.panels(set(rows))
    if (
        old["training_sha256"] != content_sha256(rows)
        or old["panels"] != panels
        or choices["plan"] != old["artifact_sha256"]
        or set(choices["decisions"]) != set(panels)
        or primary._code_identity() != old["code"]
    ):
        raise ValueError("Primary plan, sources or training cohorts differ")
    return {
        "protocol": "t2-peak-order-continuation-v1",
        "primary_plan": old["artifact_sha256"],
        "primary_choices": choices,
        "training_sha256": old["training_sha256"],
        "panels": panels,
        "code": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path(fit_engine.__file__)]
        },
        "policies": list(POLICIES),
        "continued_families": list(primary.ARMS[1:]),
        "continuation_budget": BUDGET,
        "selection": old["selection"],
        "design": (
            "Exploratory follow-up to the primary results. For each saved endpoint, "
            "keep the original, continue the primary objective, and continue with "
            "training-event peak contrasts. Both continuations receive the same "
            "start, fit events and budget. Assess all arms with original gates after "
            "locking all selection decisions. No winner chosen on omitted events."
        ),
        "split_peak_contrasts": (
            "For omitted split meals without infusion and exactly two observed "
            "prominent insulin peaks, compare I(first peak time) minus I(second "
            "peak time) using the same two measured times for each model."
        ),
        "official_validation_accessed": False,
        "test_accessed": False,
    }


def fit_panel(key: str, *, root: Path, source: Path, plan: dict, rows: dict) -> tuple:
    split = plan["panels"][key]
    original = sealed_read(source / "decisions" / f"{key}.json")
    old = sealed_read(source / "parents" / f"{key}.json")
    if (
        original["artifact_sha256"] != plan["primary_choices"]["decisions"][key]
        or original["plan"] != plan["primary_plan"]
        or old["artifact_sha256"] != original["endpoints"][primary.OLD]
        or any(original[k] != v for k, v in split.items())
    ):
        raise ValueError("Incorrect primary decision or fit membership")
    fit_rows = [rows[i] for i in split["fit_ids"]]
    models = {policy: {primary.OLD: old["value"]} for policy in POLICIES}
    endpoints = {policy: {primary.OLD: old["artifact_sha256"]} for policy in POLICIES}
    for name in primary.ARMS[1:]:
        initial = sealed_read(source / "fits" / key / f"{name}.json")
        base = initial["value"]
        if (
            initial["artifact_sha256"] != original["endpoints"][name]
            or sorted(base["fit_ids"]) != split["fit_ids"]
            or base["family"] != name
        ):
            raise ValueError("Incorrect initial endpoint or fitting schedules")
        models["primary"][name], endpoints["primary"][name] = (
            base,
            initial["artifact_sha256"],
        )
        for policy in POLICIES[1:]:
            use_order = policy == "peak_order"
            record = primary.prior.cached(
                root / "fits" / key / policy / f"{name}.json",
                {
                    "plan": plan["artifact_sha256"],
                    "primary": initial["artifact_sha256"],
                    "family": name,
                    "policy": policy,
                },
                lambda base=base, order=use_order: fit_engine.fit(
                    base, fit_rows, budget=BUDGET, use_peak_order=order
                ),
            )
            ep = record["value"]
            if (
                sorted(ep["fit_ids"]) != split["fit_ids"]
                or ep["family"] != name
                or ep["budget"] != BUDGET
                or not 0 < ep["nfev"] <= BUDGET
                or ep["primary_nfev"] != base["nfev"]
                or ep["primary_budget"] != base["budget"]
                or ep["use_peak_order"] is not use_order
            ):
                raise ValueError("Wrong continuation budget, endpoint or cohort")
            models[policy][name], endpoints[policy][name] = (
                ep,
                record["artifact_sha256"],
            )
    result = {
        "plan": plan["artifact_sha256"],
        "endpoints": endpoints,
        **split,
        "variances": original["variances"],
        "primary_decision": original["artifact_sha256"],
    }
    path = root / "decisions" / f"{key}.json"
    if path.exists():
        decision = sealed_read(path)
        if any(decision[k] != v for k, v in result.items()):
            raise ValueError("Selection receipt differs from model")
        return models, decision
    for role in ("fit", "selection"):
        by_policy = {"primary": original[role]}
        for policy in POLICIES[1:]:
            by_policy[policy] = primary._arm_scores(
                models[policy], rows, split[f"{role}_ids"], original["variances"]
            )
        result[role] = by_policy
    guard = original["selection"][primary.OLD]
    result["eligibility"] = {
        pol: {arm: primary.eligibility(g, guard) for arm, g in group.items()}
        for pol, group in result["selection"].items()
    }
    return models, sealed_write(path, result)


def peak_contrast(time: list, actual: list, predicted: list, peak_times: list) -> dict:
    """Compare concentrations at both observed peaks, keeping the signed difference."""
    indices = np.searchsorted(time, peak_times)
    if (
        len(indices) != 2
        or indices[0] >= indices[1]
        or indices[1] >= len(time)
        or not np.array_equal(np.asarray(time)[indices], peak_times)
    ):
        raise ValueError("Expected two measured peak times on the observation grid")
    early, late = indices
    obs, forecast = (float(y[early] - y[late]) for y in (actual, predicted))
    return {
        "times": peak_times,
        "observed": obs,
        "forecast": forecast,
        "same_order": bool(np.sign(obs) == np.sign(forecast)),
    }


def contrasts(root: Path, choices: dict, panels: dict) -> dict:
    """Summarize omitted uninfused split events with two observed prominent peaks."""
    result = {policy: {arm: {} for arm in primary.ARMS} for policy in POLICIES}
    for policy, arms in result.items():
        for panel in panels.values():
            for k in panel["assessment_ids"]:
                rec = sealed_read(root / "curves" / policy / f"{k}.json")
                if rec["inputs"]["choices"] != choices["artifact_sha256"]:
                    raise ValueError("Invalid forecast receipt")
                curve = rec["value"]
                measured = curve["metrics"][primary.OLD]
                peaks = (
                    measured["prominent_peaks"]["observed"]
                    if measured["meal_count"]
                    else []
                )
                if (
                    measured["meal_count"] < 2
                    or len(peaks) != 2
                    or any(curve["inputs"][primary.prior.base.INFUSION])
                ):
                    continue
                for arm in arms:
                    arms[arm][k] = peak_contrast(
                        curve["time"],
                        curve["observed"]["I"],
                        curve["predictions"][arm]["I"],
                        peaks,
                    )
    return result


def run(root: Path, source: Path = primary.DEFAULT, *, workers: int = 4) -> dict:
    """Freeze all family decisions before scoring each policy on withheld schedules."""
    if not 1 <= workers <= 4:
        raise ValueError("Choose 1-4 workers")
    rows = primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", plan_for(source, rows))
    fit_one = partial(fit_panel, root=root, source=source, plan=plan, rows=rows)
    folds = list(plan["panels"])
    if workers == 1:
        results = {fold: fit_one(fold) for fold in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(zip(folds, pool.map(fit_one, folds), strict=True))
    decisions = {fold: d for fold, (_, d) in results.items()}
    lock = sealed_write(
        root / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {fold: d["artifact_sha256"] for fold, d in decisions.items()},
        },
    )
    omitted = {
        policy: primary.assess(
            root,
            policy,
            {k: (m[policy], d) for k, (m, d) in results.items()},
            lock,
            rows,
        )
        for policy in POLICIES
    }
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "omitted": omitted,
            "decisions": decisions,
            "split_peak_contrasts": contrasts(root, lock, plan["panels"]),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=primary.DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, args.source, workers=args.workers)
    print(
        json.dumps(
            {
                p: {
                    a: g["meal_only"]["paired_peaks"]["all_within_10"]
                    for a, g in arms.items()
                }
                for p, arms in result["omitted"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
