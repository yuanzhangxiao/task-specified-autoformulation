"""Recover T2-hard 01 under the intersection of two immutable training safeguards."""

from __future__ import annotations

import numpy as np

from autoformalism.research import (
    candidate_fitting,
    candidate_recovery,
    fit_protection,
)
from autoformalism.research import (
    fit_recovery_protected as guards,
)
from autoformalism.research import (
    fit_recovery_stopping as stop,
)
from autoformalism.research.insulin_rate_profile import GAINS, Profile, mandatory
from autoformalism.staged_topology import content_hash

BUDGET = 640
CONFIRM = 320


def verify(e, record, study: Profile) -> None:
    """Bind both benchmarks to replays and check the reduced equation numerically."""
    if record["fit"] != record["report"]["fit"] or set(record["inactive"]) != {"pb0"}:
        raise ValueError("Unexpected reference or gain reduction")
    for name in ("before", "report"):
        reference = record[name]
        params = reference["fit"]["parameters"]
        replay = e.replay({"parameters": params})
        if not replay or candidate_fitting._describe(e, *replay) != reference:
            raise ValueError("Fitting reference differs on replay")
        offset, design = study.design(*np.exp([params["pr"], params["pr0"]]))
        insulin = offset + design @ np.array([params[k] for k in GAINS])
        original = np.array([row["predicted"]["I"] for row in replay[1]["curves"]])
        if np.max(abs(insulin - original)) > 1e-6:
            raise ValueError("Insulin reduction disagrees with independent rollout")


def challenge(e, record, budget):
    """Apply the original goal and preserve all constraints on both references."""
    a, b = [
        guards.guarded(e, record[name], ["train_015"], budget)
        for name in ("before", "report")
    ]
    if any(
        getattr(a, n) != getattr(b, n) for n in ("holds", "signs", "contrasts", "pairs")
    ):
        raise ValueError("Mismatched response safeguards")
    a.caps = np.minimum(a.caps, b.caps)
    a.budgets = np.minimum(a.budgets, b.budgets)
    a.allow = [tuple(v) for v in np.minimum(a.allow, b.allow)]
    return a


def seed(study: Profile, rates) -> dict:
    """At new rates project untreated predictions, then fit the dose independently."""
    offset, design = study.design(*rates)
    base, x = study.design(*study.rates)
    original = base + x @ np.array([study.anchor[k] for k in GAINS])
    # Keep meal and basal directions close to the protected solution.
    gains = np.linalg.lstsq(
        design[:15, :, :4].reshape(-1, 4), (original - offset)[:15].ravel(), rcond=None
    )[0]
    trial = study.solve(*rates)["dose"]["parameters"]
    return trial | dict(zip(GAINS[:4], gains.tolist(), strict=True))


def _record(e, record, i, start, runs, goal):
    if runs[-1]["parameters"] is None:
        return runs[-1] | {
            "runs": runs,
            "calls": sum(q["calls"] for q in runs),
            "seed_hash": content_hash(start),
            "start": i,
            "stage": "joint",
            "violations": ["no_feasible_checkpoint"],
            "eligible": False,
        }
    trial = candidate_recovery._record(
        e, "joint", i, start, runs, record["before"], goal
    )
    if "report" not in trial:
        return trial | {"eligible": False, "violations": ["failed_replay"]}
    lost = fit_protection.violations(record["report"], trial["report"])
    pair = mandatory(trial["report"])
    if any(
        v > cap + 1e-8
        for v, cap in zip(
            guards.measures(pair),
            guards.bounds(mandatory(record["report"])),
            strict=True,
        )
    ):
        lost.append("administered_response")
    return trial | {
        "eligible": bool(trial["eligible"] and not lost),
        "violations": sorted(
            set(trial["violations"] + ["incumbent/" + k for k in lost])
        ),
    }


def recover(e, record, i, start, save):
    """Checkpoints at two independent, budgeted SQP stages with fine replay."""
    first = challenge(e, record, BUDGET)
    shot = save(f"search-{i}", start, lambda: first.run(start))
    goal = challenge(e, record, CONFIRM)
    trial = _record(e, record, i, start, [shot], goal)
    trial["terminal_matches"] = False
    if not trial["eligible"]:
        return trial
    point = trial["parameters"]
    finish = save(f"confirm-{i}", point, lambda: goal.run(point))
    second = _record(e, record, i, start, [shot, finish], goal)
    if finish["success"] and finish["terminal"] and not finish["terminal_matches"]:
        # A successful terminal can lose to a slightly better checkpoint.
        # Replay the actual terminal under both anchors before accepting a tie.
        end = finish | {"parameters": finish["terminal"], "terminal_matches": True}
        confirmed = _record(e, record, i, start, [shot, end], goal)
        if confirmed["eligible"] and (
            not second["eligible"]
            or confirmed["criterion"] <= second["criterion"] + 1e-9
        ):
            confirmed["runs"] = [shot, finish]
            confirmed["feature_mse"] = confirmed["coarse_loss"]
            confirmed["replayed_terminal"] = True
            second = confirmed
    if second["eligible"] and second["criterion"] <= trial["criterion"] + 1e-9:
        second["confirmed_from"] = content_hash(point)
        return second
    trial["runs"].append(finish)
    trial["calls"] += finish["calls"]
    return trial


def summary(report):
    p = mandatory(report)
    (gp,) = [
        v
        for v in report["contrasts"]["pairs"]
        if v["on"] == p["on"] and v["off"] == p["off"] and v["target"] == "Gp"
    ]
    return {
        "nmse": report["nmse"],
        "per_target": report["per_target"],
        "meal_003_I": report["events"]["train_003"]["I"],
        "predicted": p["predicted"],
        "observed": p["observed"],
        "wave": guards.measures(p)[0],
        "relative_peak": guards.measures(p)[1],
        "dose_pass": p["adequate"],
        "glucose_contrast": {k: gp[k] for k in ("observed", "predicted", "peak_time")},
        "reasons": report["reasons"],
    }


def report(e, record, trials):
    """Keep provisional alternatives separate from a numerical stopping claim."""
    ref = record["report"]
    check = stop.assess(e, trials, ref["contrasts"]["pairs"], "joint")
    goal = challenge(e, record, CONFIRM)
    original = stop.score(e, stop.matrix(e, record["curves"]), goal)
    good = [a for a in trials if a["eligible"] and a["criterion"] < original - 1e-9]
    return {
        "anchors": {k: summary(record[k]) for k in ("before", "report")},
        "incumbent_loss": original,
        "checks": check,
        "best_improving_trial": min(good, key=lambda a: a["criterion"])["start"]
        if good
        else None,
        "trials": [
            {
                k: a.get(k)
                for k in (
                    "start",
                    "calls",
                    "success",
                    "stop",
                    "eligible",
                    "terminal_matches",
                    "criterion",
                    "violations",
                    "seed_hash",
                    "confirmed_from",
                )
            }
            | (summary(a["report"]) if "report" in a else {})
            for a in trials
        ],
    }
