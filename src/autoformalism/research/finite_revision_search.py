"""Exact selection among fixed fitted revisions using protected training features."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from math import isfinite
from numbers import Real
from typing import NamedTuple


class _Rank(NamedTuple):
    failures: int
    nmse: float
    challenger: bool
    candidate: str

    def record(self) -> dict:
        return {
            "feature_failures": self.failures,
            "nmse_sum": self.nmse,
            "is_parent": not self.challenger,
            "candidate": self.candidate,
        }


def _score(row: Mapping) -> tuple[dict[str, bool | None], Fraction]:
    """Validate a measured event and capture its exact binary64 loss."""
    if not isinstance(row, Mapping) or "error" in row:
        raise ValueError("Expected a successful event score")
    features = row.get("features")
    loss = row.get("nmse")
    if not isinstance(features, Mapping) or not features:
        raise ValueError("An event needs named shape features")
    if any(
        not isinstance(k, str) or not k or (v is not None and type(v) is not bool)
        for k, v in features.items()
    ):
        raise ValueError("Feature values must be pass, fail, or inapplicable")
    if (
        not isinstance(loss, Real)
        or isinstance(loss, bool)
        or not isfinite(loss)
        or loss < 0
    ):
        raise ValueError("An event needs finite nonnegative NMSE")
    return dict(features), Fraction.from_float(float(loss))


def _total(loss: Fraction) -> float:
    """Round the sum just once, including when comparing partial lower bounds."""
    try:
        return float(loss)
    except OverflowError as exc:
        raise ValueError("The sum of event NMSEs exceeds binary64 range") from exc


def select_revision(
    parent_id: str,
    parent: Mapping[str, dict],
    candidates: Sequence[str],
    evaluate: Callable[[str, str], dict],
    *,
    max_evaluations: int | None = None,
    exhaustive: bool = False,
) -> dict:
    """Minimize (failed features, summed NMSE, prefer parent, ID) on fixed events.

    The incumbent must preserve every parent pass on its original event. Supply
    immutable fits and deterministic event scores with a common observation
    scale and feature definition. A returned {"error": message} disqualifies the
    fitted endpoint. Malformed evidence and changed applicability raise instead.
    Modeled numerical failures must be distinguished from interrupted workers.

    Visit candidates in the supplied order and events in sorted training-ID order.
    Zero failures and zero future loss optimistically bound all unseen events.
    Pruning when this rank cannot beat a fully scored incumbent preserves the
    exhaustive winner, including its tie rules. The budget counts challenger
    event calls only. It may leave a strict interval between the lower bound
    and incumbent; cached immutable event replies permit deterministic replay.
    """
    if not isinstance(parent_id, str) or not parent_id:
        raise ValueError("Supply a named parent")
    if (
        not isinstance(parent, Mapping)
        or not parent
        or any(
            not isinstance(event, str)
            or not event.startswith("train_")
            or len(event) <= 6
            for event in parent
        )
    ):
        raise ValueError("Supply nonempty train_* event IDs")
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise ValueError("Supply an ordered sequence of candidate IDs")
    names = tuple(candidates)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Candidate IDs must be nonempty strings")
    if len(set(names)) != len(names) or parent_id in names:
        raise ValueError("Candidates must be distinct and exclude the parent")
    if max_evaluations is not None and (
        type(max_evaluations) is not int or max_evaluations < 0
    ):
        raise ValueError("Require a nonnegative integer evaluation budget")
    if type(exhaustive) is not bool:
        raise ValueError("Require a boolean exhaustive flag")

    events = sorted(parent)
    full_cost = len(names) * len(events)
    if exhaustive and max_evaluations is not None and max_evaluations < full_cost:
        raise ValueError("Exhaustive comparison needs the full event budget")
    baseline = {event: _score(parent[event]) for event in events}
    parent_failures = sum(
        value is False
        for features, _ in baseline.values()
        for value in features.values()
    )
    parent_loss = sum((loss for _, loss in baseline.values()), Fraction(0))
    incumbent = _Rank(parent_failures, _total(parent_loss), False, parent_id)
    evaluations = 0
    details = {}
    pending_bounds = []
    counts = dict.fromkeys(("eligible", "ineligible", "pruned", "pending"), 0)
    for name in names:
        loss = Fraction(0)
        failures = visited = 0
        bound = _Rank(0, 0.0, True, name)
        status, reason = "eligible", "complete"
        witness = None
        for event in events:
            if not exhaustive and bound >= incumbent:
                status, reason = "pruned", "cannot_improve_incumbent"
                break
            if evaluations == max_evaluations:
                status, reason = "pending", "budget_exhausted"
                pending_bounds.append(bound)
                break
            row = evaluate(name, event)
            evaluations += 1
            visited += 1
            if isinstance(row, Mapping) and "error" in row:
                if set(row) != {"error"} or not isinstance(row["error"], str):
                    raise ValueError("Malformed forecast error receipt")
                if witness is None:
                    reason = "forecast_error"
                    witness = {"event": event, "error": row["error"]}
            else:
                features, event_loss = _score(row)
                reference = baseline[event][0]
                if features.keys() != reference.keys() or any(
                    (v is None) != (reference[k] is None) for k, v in features.items()
                ):
                    raise ValueError(f"Inconsistent feature applicability for {event}")
                lost = sorted(k for k, v in features.items() if reference[k] and not v)
                if lost and witness is None:
                    reason = "protected_feature_lost"
                    witness = {"event": event, "features": lost}
                failures += sum(value is False for value in features.values())
                loss += event_loss
                bound = _Rank(failures, _total(loss), True, name)
            if witness is not None:
                status = "ineligible"
                if not exhaustive:
                    break
        if status == "eligible":
            incumbent = min(incumbent, bound)
        counts[status] += 1
        details[name] = {
            "status": status,
            "reason": reason,
            "evaluations": visited,
            "bound": None if witness is not None else bound.record(),
            "witness": witness,
        }

    lower = min([incumbent, *pending_bounds])
    certified = lower == incumbent
    return {
        "selected": incumbent.candidate,
        "certified": certified,
        "status": "certified" if certified else "budget_limited",
        "incumbent": incumbent.record(),
        "lower_bound": lower.record(),
        "evaluations": evaluations,
        "exhaustive_evaluations": full_cost,
        "counts": counts,
        "candidates": details,
    }
