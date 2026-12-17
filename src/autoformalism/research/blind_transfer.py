"""Compare local storage with a conserved incoming transfer in masked training data.

The interface assumes known surveyed areas, measured initial levels, two
piecewise-linear volumetric inputs and a threshold outlet at each store. Neither
connectivity nor any text or task identifier is an argument. A local volume
bound does not depend on the outlet power assumed in the predictive experiment.
"""

from __future__ import annotations

from fractions import Fraction
from math import sqrt

import numpy as np

from autoformalism.research import common_balance, isolated_store
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.discovery_checks import MEAN_LIMIT
from autoformalism.research.discovery_transfers import _Store
from autoformalism.search.topology_compatibility import CompleteTrajectory

ARMS = ("isolated", "linked")
ALLOWANCES = (0.01, 0.1)
LIMIT = 6
BUDGET = {"seed": 100, "starts": 2, "max_evaluations": 200, "wall_seconds": 600.0}


def contracts(survey: dict) -> dict:
    """Always offer both hypotheses, using identical measured local roles."""
    local = survey["sink"]
    return {
        "linked": {"balance": survey},
        "isolated": {
            "mode": "isolated",
            "targets": [local["level"]],
            "required_inputs": [local["inflow"]],
            "isolated_store": local,
        },
    }


def local_ceiling(survey: dict, rows: list[dict]) -> dict:
    """Check h(t) <= h(0) + integral(q)/A at every post-start knot.

    Require exact initial depth, geometry, forcing and no additional source.
    Use exact rational comparisons on the supplied numbers and reported absolute
    error allowances. Neither allowance is an asserted bound on random noise.
    """
    events = solver._rows(rows, "train")
    store = isolated_store._bind(contracts(survey)["isolated"], events)
    common_balance._stores({"balance": survey}, events[0])
    return _ceiling(store, events)


def _ceiling(store: _Store, events: list[CompleteTrajectory]) -> dict:
    """Apply the local bound to a validated store and its training events."""
    sd = float(np.std(np.concatenate([r.targets[store.level] for r in events])))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Expected nonconstant finite survey observations")
    errors = {str(a): a * sd for a in ALLOWANCES}
    witnesses = []
    counts = dict.fromkeys(errors, 0)
    for event in events:
        h = list(map(Fraction, event.targets[store.level]))
        q = list(map(Fraction, event.inputs[store.inflow]))
        t = list(map(Fraction, event.time))
        area = Fraction(event.covariates[store.area])
        ceiling = h[0]
        gaps = []
        for i in range(1, len(t)):
            ceiling += (t[i] - t[i - 1]) * (q[i] + q[i - 1]) / (2 * area)
            gaps.append((h[i] - ceiling, -i))
        gap, neg_index = max(gaps)
        for key, error in errors.items():
            counts[key] += int(gap > Fraction(error))
        witnesses.append(
            {
                "event": event.trajectory_id,
                "time": float(t[-neg_index]),
                "observed": float(h[-neg_index]),
                "ceiling": float(h[-neg_index] - gap),
                "signed_gap": float(gap),
            }
        )
    return {
        "sd": sd,
        "errors": errors,
        "exceeding_events": counts,
        "largest_gap": max(0.0, max(w["signed_gap"] for w in witnesses)),
        "witnesses": witnesses,
    }


def _audit(arm: str, contract: dict, spec: dict, fit: dict, rows: list[dict]) -> list:
    """Verify the physical constraints on both fitting and omitted trajectories."""
    if arm == "isolated":
        return isolated_store.checks(contract, spec, fit, rows)
    fitted = spec | {"formula": spec["formula"] | {"parameters": fit["parameters"]}}
    return common_balance.checks(contract, rows, fitted)["reasons"]


def _fit(arm: str, contract: dict, spec: dict, training: list[dict]) -> dict:
    fit = solver.fit_formula(spec["graph"], spec["formula"], training, **BUDGET)
    if fit.pop("seconds") >= BUDGET["wall_seconds"]:
        raise RuntimeError("Interrupted fit. Resume with the same evaluation cap.")
    reasons = (
        _audit(arm, contract, spec, fit, training)
        if fit["status"] == "fitted"
        else [fit["status"]]
    )
    return {"fit": fit, "reasons": reasons}


def _forecast(
    arm: str, contract: dict, spec: dict, fit: dict, held: list[dict]
) -> dict:
    """The solver initializes from measured t0 and scores only later knots."""
    events = solver._rows(held, "train")
    name = next(iter(events[0].targets))
    scales = np.asarray([fit["scales"][name]])
    result = solver._check_grid(
        spec["graph"],
        spec["formula"],
        events,
        fit["parameters"],
        [name],
        scales,
        curves=True,
    )
    result["nmse"] = None
    if result["status"] != "scored":
        return result
    reasons = _audit(arm, contract, spec, fit, held)
    if reasons:
        return result | {"status": "unverified", "reasons": reasons}
    curve = result["curves"][0]
    diff = np.subtract(curve["predicted"][name], curve["observed"][name])[1:]
    return result | {"nmse": float(np.mean((diff / scales[0]) ** 2))}


def _rank(pool: list[dict], diverse: bool) -> list[dict]:
    """Give each available measured-store outlet law a turn before repeating."""
    if not diverse:
        return pool
    leaders, others = [], []
    seen = set()
    for spec in pool:
        evidence = spec["evidence"]
        free = "shape_" + evidence["external_outlet"] in spec["formula"]["parameters"]
        law = "free" if free else evidence["power_starts"][-1]
        (others if law in seen else leaders).append(spec)
        seen.add(law)
    return leaders + others


def fold(
    survey: dict, rows: list[dict], omit: str | None, *, diverse: bool = False
) -> dict:
    """Construct and rank entirely inside one fold, then forecast the omitted event."""
    events = sorted(rows, key=lambda r: r["trajectory_id"])
    solver._rows(events, "train")
    held = [r for r in events if r["trajectory_id"] == omit]
    if omit is not None and len(held) != 1:
        raise ValueError("Expected an existing training event to omit")
    training = [r for r in events if r["trajectory_id"] != omit]
    options = contracts(survey)
    local = isolated_store.generate(options["isolated"], training, LIMIT)
    pools = {
        "linked": common_balance.generate(options["linked"], training),
        "isolated": [case["spec"] for case in local["shortlist"]],
    }
    result = {"omitted": omit, "training": [r["trajectory_id"] for r in training]}
    for arm, candidates in pools.items():
        pool = _rank(candidates, diverse)
        contract = options[arm]
        fits = [_fit(arm, contract, spec, training) for spec in pool[:LIMIT]]
        winner = min(
            (i for i, f in enumerate(fits) if not f["reasons"]),
            key=lambda i: (
                fits[i]["fit"]["training_nmse"],
                len(fits[i]["fit"]["parameters"]),
                pool[i]["family"],
            ),
            default=None,
        )
        forecast = None
        if held and winner is not None:
            forecast = _forecast(arm, contract, pool[winner], fits[winner]["fit"], held)
        result[arm] = {
            "pool": pool,
            "fits": fits,
            "winner": winner,
            "forecast": forecast,
        }
    return result


def recommend(nmse: dict, conflict: bool, tolerance: float) -> dict:
    """Prefer the simpler adequate model within a normalized RMSE window."""
    if set(nmse) != set(ARMS) or any(
        v is not None and (not np.isfinite(v) or v < 0) for v in nmse.values()
    ):
        raise ValueError("Expected finite nonnegative forecast errors")
    if None in nmse.values() or min(nmse.values()) > MEAN_LIMIT:
        return {
            "decision": "undetermined",
            "basis": "incomplete or inadequate forecasts",
        }
    local, linked = nmse["isolated"], nmse["linked"]
    if conflict:
        if linked < local:
            return {
                "decision": "linked",
                "basis": "conditional local contradiction and lower error",
            }
        return {
            "decision": "undetermined",
            "basis": "physical and predictive evidence disagree",
        }
    if local <= MEAN_LIMIT and sqrt(local) <= sqrt(linked) + tolerance:
        return {
            "decision": "isolated",
            "basis": "adequate simpler forecast, no proof of isolation",
        }
    return {"decision": "linked", "basis": "predictive advantage only"}


def decide(bound: dict, folds: list[dict], refit: dict) -> dict:
    """Summarize matched forecasts without treating overlapping folds as independent."""
    ids = set(refit["training"])
    if (
        refit["omitted"] is not None
        or len(folds) < 2
        or len(folds) != len(ids)
        or {f["omitted"] for f in folds} != ids
        or any(set(f["training"]) != ids - {f["omitted"]} for f in folds)
        or {w["event"] for w in bound["witnesses"]} != ids
    ):
        raise ValueError("Expected complete, disjoint leave-one-event-out folds")
    losses = {
        arm: [(f[arm]["forecast"] or {}).get("nmse") for f in folds] for arm in ARMS
    }
    scores = {k: None if None in v else float(np.mean(v)) for k, v in losses.items()}
    pairs = [pair for pair in zip(*losses.values(), strict=True) if None not in pair]
    wins = {arm: sum(p[i] < p[1 - i] for p in pairs) for i, arm in enumerate(ARMS)}
    sensitivity = {}
    for a in ALLOWANCES:
        verdict = recommend(scores, bound["exceeding_events"][str(a)] > 0, a)
        if any(refit[arm]["winner"] is None for arm in ARMS):
            verdict = {"decision": "undetermined", "basis": "incomplete final fits"}
        sensitivity[str(a)] = verdict
    return sensitivity[str(ALLOWANCES[0])] | {
        "sensitivity": sensitivity,
        "bound": bound,
        "nmse": scores,
        "wins": wins,
        "folds": folds,
        "refit": refit,
    }
