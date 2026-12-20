"""Comparable output-gain fitting and conservative checks before retaining an edit."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite

import numpy as np

from autoformalism.research import candidate_fitting as fit
from autoformalism.research import fit_protection, guarded_fit, response_shape
from scripts import forecast_domain, recovery_admission, recovery_feedback
from scripts import orion_signed_engine as signed

from . import parents, tangent

RESOLUTION = 4
CALLS = 100  # Limit per SLSQP solve in recovery_feedback._solve.


def _audit(e, point: dict) -> tuple[dict, list, dict]:
    """Independent free rollout including physical domain and first-order responses."""
    outcome = {"parameters": point}
    pair = e.replay(outcome)
    if pair is None:
        raise ArithmeticError(
            "Rejected free rollout " + str(outcome.get("replay_reasons"))
        )
    model, measured = pair
    r = fit._describe(e, model, measured)
    curves = measured["curves"]
    r["response_shape"] = response_shape.assess(r, curves)
    c = e.contract
    if signed.FREE in c["target_domains"].values():
        issues = signed.audit(c, e.spec, model, e.train)
    else:
        issues = guarded_fit.check(e, point)["reasons"]
        if forecast_domain.check(c, e.spec, model, e.train):
            issues = [*issues, "between-sample domain"]
    if issues:
        raise ArithmeticError("Unconfirmed domain " + str(issues))
    return r, curves, model


def summarize(r: dict) -> dict:
    (y,) = r["per_target"]
    events = {k: v[y] for k, v in r["events"].items()}
    return {
        "nmse": r["nmse"],
        "events": events,
        "worst": max(events.values()),
        "reasons": r["reasons"],
        "grid_gap": r["grid_gap"],
        "response": r["response_shape"]["status"],
    }


def reference(case: dict) -> dict:
    """Evaluate the original equation once on the common finer replay grid."""
    e = parents.engine(case, case["spec"], RESOLUTION)
    r, curves, _ = _audit(e, e.formula["parameters"])
    return {"report": r, "scores": summarize(r), "curves": curves}


def protections(ref: dict, report: dict) -> list[str]:
    """Both starts must clear existing checks and preserve all protected responses."""
    reasons = fit_protection.violations(ref, report) + report["reasons"]
    if report["fit"]["effective_sources"] != ref["fit"]["effective_sources"]:
        reasons.append("changed active graph")
    if report["response_shape"]["status"] == "mismatch":
        reasons.append("response shape")
    if report["contrasts"]["failures"] or report["contrasts"]["unresolved"]:
        reasons.append("intervention contrast")
    return sorted(set(reasons))


def trial(e, ref: dict, index: int) -> dict:
    """A failed optimization consumes a slot, including starts that never settle."""
    free = tangent.gains(e)
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            item = recovery_feedback._solve(e, ref, index, free)
        if not item.get("success") or not 0 < item["calls"] <= CALLS:
            raise ValueError("Invalid solver receipt")
        for k, v in e.formula["parameters"].items():
            if k not in free and item["parameters"][k] != v:
                raise ValueError("Changed a protected coefficient")
        e.set_resolution(2 * RESOLUTION)
        r, _, _ = _audit(e, item["parameters"])
        return {
            "start": index,
            "terminal_matches": item["parameters"] == r["fit"]["parameters"],
            "shot": item,
            "training_nmse": r["nmse"],
            "objective": item["objective"],
            "violations": protections(ref, r),
            "report": summarize(r),
        }
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {"start": index, "violations": [str(exc)], "terminal_matches": False}
    finally:
        if e.substeps != RESOLUTION:
            e.set_resolution(RESOLUTION)


def accept(attempts: list[dict]) -> bool:
    """Check independent numerical agreement and two genuinely different starts."""
    pair = [a | {"start": i} for i, a in enumerate(attempts)]
    return (
        len(pair) == 2
        and fit._agreement(pair, 2)
        and all(
            isfinite(a[k]) and a[k] >= 0
            for a in pair
            for k in ("training_nmse", "objective")
        )
        and pair[0]["shot"]["initial"] != pair[1]["shot"]["initial"]
    )


def attempt(
    case: dict, spec: dict, first: dict, current: dict, visit: int, checkpoint
) -> dict:
    """Confirm newly retained responses too. The initial guard never drifts."""
    reasons, _ = recovery_admission.screen(case["contract"], spec, case["rows"])
    if reasons:
        return {"status": "screen", "reasons": reasons, "trials": []}
    e = parents.engine(case, spec, RESOLUTION)
    attempts = [checkpoint(i, lambda i=i: trial(e, first, i)) for i in (0, visit + 1)]
    result = {"status": "rejected", "trials": attempts}
    if not accept(attempts):
        return result
    best = min(attempts, key=lambda x: x["training_nmse"])
    if best["training_nmse"] >= current["nmse"] - max(1e-12, 1e-9 * current["nmse"]):
        return result | {"status": "no improvement"}
    spec = deepcopy(spec)
    spec["formula"]["parameters"] = best["shot"]["parameters"]
    audit = reference({**case, "spec": spec})
    r = audit["report"]
    # The fitting check used 8 and 16 steps, the common score uses 4 and 8.
    # The same protections must survive on both grids.
    bad = protections(first, r) + protections(current, r)
    if bad or r["nmse"] >= current["nmse"] - max(1e-12, 1e-9 * current["nmse"]):
        return result | {"status": "independent replay", "reasons": sorted(set(bad))}
    return result | {
        "status": "improved",
        "selected": best["start"],
        "model": spec,
        "evaluation": audit,
    }
