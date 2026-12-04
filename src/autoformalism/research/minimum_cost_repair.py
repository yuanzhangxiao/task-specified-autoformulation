"""Minimum-cost adequate repairs in a finite catalogue of fitted models."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from fractions import Fraction
from math import isfinite
from numbers import Real

from autoformalism.research.finite_revision_search import _score


def _score_candidate(
    name: str,
    reference: dict[str, dict[str, bool | None]],
    evaluate: Callable[[str, str], dict],
    nmse_sum_limit: Fraction | None,
    remaining: int | None,
    exhaustive: bool,
) -> dict:
    """Return an event witness, a fully measured success, or an unfinished trial."""
    loss = Fraction(0)
    visited = 0
    witness = None
    forecast_failed = False
    for event, expected in reference.items():
        if visited == remaining:
            return {"status": "pending", "evaluations": visited}
        row = evaluate(name, event)
        visited += 1
        if isinstance(row, Mapping) and "error" in row:
            if set(row) != {"error"} or not isinstance(row["error"], str):
                raise ValueError("Malformed forecast error receipt")
            forecast_failed = True
            if witness is None:
                witness = {"event": event, "forecast_error": row["error"]}
        else:
            features, event_loss = _score(row)
            if features.keys() != expected.keys() or any(
                (features[k] is None) != (v is None) for k, v in expected.items()
            ):
                raise ValueError(f"Inconsistent feature applicability for {event}")
            loss += event_loss
            failed = sorted(k for k, value in features.items() if value is False)
            if witness is None and failed:
                witness = {"event": event, "failed_features": failed}
            if witness is None and nmse_sum_limit is not None and loss > nmse_sum_limit:
                witness = {
                    "event": event,
                    "mean_nmse_lower_bound": float(loss / len(reference)),
                }
        if witness is not None and not exhaustive:
            break
    result = {
        "status": "adequate" if witness is None else "inadequate",
        "evaluations": visited,
        "witness": witness,
    }
    if visited == len(reference) and not forecast_failed:
        result["mean_nmse"] = float(loss / len(reference))
    return result


def minimum_cost_repairs(
    costs: Mapping[str, int],
    reference: Mapping[str, dict],
    evaluate: Callable[[str, str], dict],
    *,
    qualify: Callable[[str], str | None] | None = None,
    max_mean_nmse: float | None = None,
    max_evaluations: int | None = None,
    exhaustive: bool = False,
) -> dict:
    """Find every adequate candidate at the lowest registered nonnegative integer cost.

    Supply a fixed catalogue and immutable forecasts. Include the unedited parent
    in the catalogue if it is eligible. The reference scores fix feature names
    and applicability independently of the challengers. All applicable features
    must pass on every event, which includes every protected parent pass. The
    optional limit bounds the equal-event mean NMSE on the same selection panel.

    The qualification callback may perform training fits and public checks. It
    returns None for an admitted fitted model or a nonempty rejection reason.
    An evaluator returns the same score schema as the reference, or an explicit
    {"error": message} for a deterministic forecast failure. Operational failures
    must propagate. Seal fits and scores in the callbacks for deterministic resume.

    Visit all candidates of one cost in ID order before advancing. One adequate
    fit certifies the minimum cost because all cheaper candidates have been
    resolved. Completing that cost tier certifies the entire minimizing set.
    An evaluation budget counts candidate-event calls. Exhaustive mode evaluates
    every event of every admitted candidate at every cost as an independent
    control on early exits. Neither mode quantifies over alternative fit vectors.
    """
    if not isinstance(costs, Mapping) or any(
        not isinstance(name, str) or not name or type(cost) is not int or cost < 0
        for name, cost in costs.items()
    ):
        raise ValueError("Supply candidate IDs with nonnegative integer costs")
    if (
        not isinstance(reference, Mapping)
        or not reference
        or any(
            not isinstance(e, str) or not e.startswith("train_") or len(e) <= 6
            for e in reference
        )
    ):
        raise ValueError("Supply a nonempty panel of train_* events")
    if max_evaluations is not None and (
        type(max_evaluations) is not int or max_evaluations < 0
    ):
        raise ValueError("Require a nonnegative integer evaluation budget")
    if type(exhaustive) is not bool:
        raise ValueError("Require a boolean exhaustive flag")
    if (
        exhaustive
        and max_evaluations is not None
        and max_evaluations < len(costs) * len(reference)
    ):
        raise ValueError("Exhaustive mode requires the full event budget")
    limit = None
    if max_mean_nmse is not None:
        if (
            not isinstance(max_mean_nmse, Real)
            or isinstance(max_mean_nmse, bool)
            or not isfinite(max_mean_nmse)
            or max_mean_nmse < 0
        ):
            raise ValueError("Require a finite nonnegative mean NMSE limit")
        limit = Fraction.from_float(float(max_mean_nmse)) * len(reference)

    features = {e: _score(reference[e])[0] for e in sorted(reference)}
    adequate = []
    best_cost = None
    pending_costs = []
    records = {}
    evaluations = qualifications = 0
    for name, cost in sorted(costs.items(), key=lambda item: (item[1], item[0])):
        if not exhaustive and best_cost is not None and cost > best_cost:
            result = {"status": "higher_cost", "evaluations": 0}
        elif evaluations == max_evaluations:
            result = {"status": "pending", "evaluations": 0}
        else:
            qualifications += 1
            reason = qualify(name) if qualify is not None else None
            if reason is None:
                remaining = (
                    None if max_evaluations is None else max_evaluations - evaluations
                )
                result = _score_candidate(
                    name, features, evaluate, limit, remaining, exhaustive
                )
                evaluations += result["evaluations"]
            elif isinstance(reason, str) and reason:
                result = {
                    "status": "qualification_failed",
                    "reason": reason,
                    "evaluations": 0,
                }
            else:
                raise ValueError("Qualification must return None or a rejection reason")
        if result["status"] == "pending":
            pending_costs.append(cost)
        elif result["status"] == "adequate" and best_cost in (None, cost):
            best_cost = cost
            adequate.append(name)
        records[name] = {"cost": cost, **result}

    if pending_costs:
        status = "budget_limited"
    elif adequate:
        status = "minimum_found"
    else:
        status = "no_adequate_repair"
    return {
        "status": status,
        "minimum_cost": best_cost,
        "adequate": adequate,
        "minimum_cost_certified": best_cost is not None,
        "certified": not pending_costs,
        "unresolved_cost_lower_bound": min(pending_costs, default=None),
        "evaluations": evaluations,
        "qualifications": qualifications,
        "counts": dict(Counter(r["status"] for r in records.values())),
        "candidates": records,
    }
