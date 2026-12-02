"""Compare automated revision and matched saturation alternatives on T2 training."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import equation_shape_nomination as rules
from scripts import run_t2_peak_recovery_fit as prior
from scripts import t2_saturating_meal_fit as engine
from scripts import t2_shape_nomination as adapter

DEFAULT = prior.DEFAULT.parent / "t2-saturating-meal-v1"
PROTOCOL = "t2-saturating-meal-v1"
BUDGET = prior.old.BUDGET
SOURCE = prior.old.DEFAULT
REFERENCE = prior.old.prior.DEFAULT
ARMS = ("linear", "saturate_meal", "saturate_glucose")
SELECTION = (
    "Advance the nominated form if it preserves full selection acceptance and "
    "the count passing joint peak/recovery, lowers average insulin NMSE, and "
    "does not raise mean three-target NMSE across the four selection events. "
    "Otherwise retain linear. Full qualification is reported separately."
)


def choose(nomination: str, selection: dict) -> tuple[str, str]:
    """Compare only the nominated edit with its linear control on selection events."""
    if nomination == "retain_linear":
        return "linear", "No fitting-evidence nomination"
    if nomination not in ARMS[1:]:
        raise ValueError("Unregistered nomination")
    base, new = selection["linear"], selection[nomination]
    if base["qualified"] and not new["qualified"]:
        return "linear", "Lost selection qualification"
    if new["joint_pass"] < base["joint_pass"]:
        return "linear", "Fewer selection events passed peak and recovery checks"
    tolerance = 1e-10
    if new["insulin_nmse"] >= base["insulin_nmse"] - tolerance:
        return "linear", "Selection insulin NMSE did not decrease"
    if new["full_nmse"] > base["full_nmse"] + tolerance:
        return "linear", "Selection three-target NMSE increased"
    return (
        nomination,
        "Nominated edit improved selection insulin NMSE and passed safeguards",
    )


def make_plan(source: Path, reference: Path, rows: dict, budget: int) -> dict:
    """Freeze model ancestors, schedules, revision grammar and decision rule."""
    ancestor = prior.make_plan(source, reference, rows, budget)
    files = (
        __file__,
        prior.__file__,
        engine.__file__,
        adapter.__file__,
        rules.__file__,
    )
    return ancestor | {
        "protocol": PROTOCOL,
        "arms": list(ARMS),
        "modes": list(ARMS),
        "sources": ["simulated"],
        "starts": list(engine.STARTS),
        "nomination": (
            "Screen both named nonnegative linear terms against nested saturation "
            "on the eight fitting events before any nonlinear refit. The other "
            "arms are matched comparisons."
        ),
        "selection": SELECTION,
        "code": ancestor["code"]
        | {
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in files
        },
        "test_accessed": False,
        "official_validation_accessed": False,
    }


def score(ep: dict, row: dict, variances: dict, factor: int = 1):
    """Run from time zero and score prominent peaks and late recovery."""
    n = factor * ep["reference"]["substeps"]
    pred = engine.predict(ep, row, "simulated", substeps=n)
    m = prior.old.prior.scores.measure(row, pred, variances)
    observed, detail = prior.recovery_details(m, row, pred["I"], "simulated")
    return pred, m, observed, detail


def selection_scores(metrics: dict, details: dict, rows: dict, reference: dict) -> dict:
    gates = prior.old.prior.previous.eligibility(
        prior.old.prior.scores.summarize(rows, metrics), reference
    )
    return {
        "qualified": gates["all_criteria"],
        "gates": gates,
        "joint_pass": sum(v["peak_recovery_pass"] is True for v in details.values()),
        "insulin_nmse": float(np.mean([v["insulin_nmse"] for v in details.values()])),
        "full_nmse": float(np.mean([v["full_nmse"] for v in details.values()])),
    }


def fit_fold(
    fold: str, *, plan: dict, root: Path, source: Path, reference: Path, rows: dict
) -> dict:
    """Nominate on fit rows, fit matched arms and decide on selection rows."""
    split = plan["panels"][fold]
    parent, models = prior.selection_models(source, fold, plan)
    baseline = sealed_read(reference / "decisions" / f"{fold}.json")
    if baseline["artifact_sha256"] != plan["reference_decisions"][fold]:
        raise ValueError("Selection reference changed")
    ep = models["simulated_parent"]
    fit_rows = [rows[i] for i in split["fit_ids"]]
    identity = {
        "plan": plan["artifact_sha256"],
        "fold": fold,
        "parent": parent["chosen_sha256"]["simulated"],
    }
    cached = prior.old.cached
    nomination = cached(
        root / "nominations" / f"{fold}.json",
        identity,
        partial(adapter.nominate, ep, fit_rows),
    )
    variance = parent["variances"]
    winners, digests, selection, fine_selection, trials = {}, {}, {}, {}, {}
    events = {k: {} for k in ("fit", "selection")}
    for arm in ARMS:
        starts = {}
        for start in engine.STARTS:
            rec = cached(
                root / "fits" / fold / f"{arm}-{start}.json",
                identity | {"arm": arm, "start": start},
                partial(
                    engine.fit,
                    ep,
                    fit_rows,
                    arm,
                    start=start,
                    budget=plan["budget_per_start"],
                ),
            )
            fit = rec["value"]
            if (
                fit["shape_arm"] != arm
                or fit["budget"] != plan["budget_per_start"]
                or not 0 < fit["nfev"] <= fit["budget"]
                or sorted(fit["fit_ids"]) != split["fit_ids"]
            ):
                raise ValueError("Fit does not match frozen plan")
            starts[start] = rec
        winner = min(engine.STARTS, key=lambda s: starts[s]["value"]["objective"])
        winners[arm], digests[arm] = winner, starts[winner]["artifact_sha256"]
        best = starts[winner]["value"]
        trials[arm] = {
            k: {n: v["value"][n] for n in ("nfev", "status", "objective", "curvature")}
            for k, v in starts.items()
        }
        for role in events:
            metrics, fine_metrics, details, fine_details = {}, {}, {}, {}
            for i in split[role + "_ids"]:
                _, m, observed, detail = score(best, rows[i], variance)
                record = events[role].setdefault(
                    i, {"observed": observed, "scores": {}}
                )
                record["scores"][arm] = details[i] = detail
                metrics[i] = m
                if role == "selection":
                    _, fine_metrics[i], _, fine_details[i] = score(
                        best, rows[i], variance, 4
                    )
            if role == "selection":
                control = baseline["selection"][prior.old.prior.primary.OLD]
                selection[arm] = selection_scores(metrics, details, rows, control)
                fine_selection[arm] = selection_scores(
                    fine_metrics, fine_details, rows, control
                )
    proposed = nomination["value"]["decision"]
    chosen, reason = choose(proposed, selection)
    return sealed_write(
        root / "decisions" / f"{fold}.json",
        identity
        | split
        | {
            "nomination_receipt": nomination["artifact_sha256"],
            "nomination": proposed,
            "chosen_arm": chosen,
            "reason": reason,
            "selection": selection,
            "grid_selection_arm": choose(proposed, fine_selection)[0],
            "fine_selection": fine_selection,
            "winners": winners,
            "chosen_sha256": digests,
            "trials": trials,
            "events": events,
            "variances": variance,
        },
    )


def run(
    root: Path,
    *,
    source: Path = SOURCE,
    reference: Path = REFERENCE,
    budget: int = BUDGET,
    workers: int = 4,
) -> dict:
    """Freeze all four decisions before opening any omitted event for assessment."""
    if type(budget) is not int or budget < 2 or workers not in (1, 2, 3, 4):
        raise ValueError("Require budget >=2 and one to four workers")
    rows = prior.old.prior.primary.prior.base.load_rows()
    plan = sealed_write(root / "plan.json", make_plan(source, reference, rows, budget))
    folds = list(plan["panels"])
    builder = partial(
        fit_fold, root=root, source=source, reference=reference, plan=plan, rows=rows
    )
    if workers == 1:
        decisions = {f: builder(f) for f in folds}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            decisions = dict(zip(folds, pool.map(builder, folds), strict=True))
    choices = sealed_write(
        root / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {f: d["artifact_sha256"] for f, d in decisions.items()},
        },
    )
    omitted, changed = {}, {}
    for fold, decision in decisions.items():
        omitted[fold] = {}
        for arm, start in decision["winners"].items():
            ep = prior.read_winner(
                root, fold, arm, start, decision["chosen_sha256"][arm]
            )
            for i in decision["assessment_ids"]:
                row = rows[i]
                y, _, observed, detail = score(ep, row, decision["variances"])
                _, _, _, fine = score(ep, row, decision["variances"], 4)
                if i in ep["fit_ids"] or i in decision["selection_ids"]:
                    raise ValueError("Omitted event was used for this fold")
                fields = (
                    "peak_recovery_pass",
                    "peak_pass",
                    "joint_timing",
                    "height_pass",
                    "recovery_pass",
                )
                changes = {
                    k: [detail[k], fine[k]] for k in fields if detail[k] != fine[k]
                }
                if changes:
                    changed[fold + "/" + i + "/" + arm] = changes
                event = omitted[fold].setdefault(
                    i, {"observed": observed, "scores": {}}
                )
                event["scores"][arm] = detail
                sealed_write(
                    root / "curves" / fold / arm / f"{i}.json",
                    {
                        "choices": choices["artifact_sha256"],
                        "event": i,
                        "arm": arm,
                        "time": row["time"],
                        "observed": row["targets"],
                        "inputs": row["inputs"],
                        "predicted": {k: v.tolist() for k, v in y.items()},
                    },
                )
    if sorted(i for d in omitted.values() for i in d) != sorted(rows):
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
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "decisions": {
                f: {k: v for k, v in d.items() if k != "events"}
                for f, d in decisions.items()
            },
            "events": {
                r: {f: d["events"][r] for f, d in decisions.items()}
                for r in ("fit", "selection")
            }
            | {"omitted": omitted},
            "groups": groups,
            "grid_changed_event_checks": changed,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, budget=args.budget, workers=args.workers)
    print(result["artifact_sha256"])
