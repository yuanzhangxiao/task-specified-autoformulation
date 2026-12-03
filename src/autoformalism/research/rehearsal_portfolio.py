"""Choose reportable hypotheses from matched whole-event training evidence."""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import combinations
from numbers import Real

MIN_IMPROVED_EVENTS = 2


def _check_events(events: Mapping[str, dict]) -> None:
    for name, event in events.items():
        if not isinstance(name, str) or not name.startswith("train_"):
            raise ValueError(
                "Only whole events identified as train_* may enter selection"
            )
        loss, features = event["nmse"], event["features"]
        if (
            isinstance(loss, bool)
            or not isinstance(loss, Real)
            or not math.isfinite(loss)
            or loss < 0
        ):
            raise ValueError(f"{name} requires a finite nonnegative NMSE")
        if not isinstance(features, Mapping) or any(
            not isinstance(k, str) or (v is not None and type(v) is not bool)
            for k, v in features.items()
        ):
            raise ValueError(f"{name} requires named boolean or inapplicable features")


def _material(delta: float, margin: float) -> bool:
    """Guard equality at a decimal decision boundary against rounding error."""
    return delta > margin and not math.isclose(
        delta, margin, rel_tol=1e-12, abs_tol=1e-14
    )


def _compare(
    left: str, right: str, candidates: Mapping[str, dict], margin: float
) -> dict:
    a, b = candidates[left]["events"], candidates[right]["events"]
    paired = {}
    better: dict[str, list[str]] = {left: [], right: []}
    for name in sorted(a):
        a_feat, b_feat = a[name]["features"], b[name]["features"]
        delta = float(a[name]["nmse"] - b[name]["nmse"])
        a_only = sorted(k for k, v in a_feat.items() if v and not b_feat[k])
        b_only = sorted(k for k, v in b_feat.items() if v and not a_feat[k])
        if a_only or _material(-delta, margin):
            better[left].append(name)
        if b_only or _material(delta, margin):
            better[right].append(name)
        paired[name] = {
            "left_minus_right_nmse": delta,
            "features_passed_only_by_left": a_only,
            "features_passed_only_by_right": b_only,
        }
    mean_delta = math.fsum(x["left_minus_right_nmse"] for x in paired.values()) / len(a)
    # Requiring a lower mean for strict dominance on identical features
    # prevents cycles when many individually submargin losses outweigh two wins.
    a_feature_gain = any(x["features_passed_only_by_left"] for x in paired.values())
    b_feature_gain = any(x["features_passed_only_by_right"] for x in paired.values())
    winner = None
    if not better[left] and not better[right]:
        relation = "within_margin_on_assessed_scores"
    elif better[left] and better[right]:
        relation = "tradeoff"
    elif len(better[left]) >= MIN_IMPROVED_EVENTS and (
        a_feature_gain or mean_delta < 0
    ):
        winner, relation = left, "dominates"
    elif len(better[right]) >= MIN_IMPROVED_EVENTS and (
        b_feature_gain or mean_delta > 0
    ):
        winner, relation = right, "dominates"
    elif max(map(len, better.values())) >= MIN_IMPROVED_EVENTS:
        relation = "aggregate_tradeoff"
    else:
        relation = "insufficient_replication"
    return {
        "left": left,
        "right": right,
        "relation": relation,
        "winner": winner,
        "mean_left_minus_right_nmse": mean_delta,
        "improved_events": better,
        "events": paired,
    }


def select_portfolio(
    candidates: Mapping[str, dict], *, limit: int = 3, nmse_margin: float = 0.01
) -> dict:
    """Retain distinct, empirically nondominated hypotheses up to a reporting cap.

    Each candidate supplies hypothesis, complexity, valid, and events. Events
    pair a whole-training-event NMSE with named pass/fail features. None means
    inapplicable for every model on that event. Missing a measurable prediction
    must be recorded as a failure. The adapter certifies hard validity and the
    shared scale and design of the held-out *training* event forecasts.

    A model dominates another only if it loses no passing feature, worsens no
    event NMSE beyond the margin and gains on at least two events. If it gains
    no features its mean NMSE must also improve. The default margin is one
    percentage point of the variance used to normalize the error. The rule is
    descriptive. Similar losses and feature scores can arise from distinct
    trajectories. An optional realization ID can explicitly identify aliases.

    Rank surviving hypotheses by count of passed event features, mean event
    NMSE, complexity, then identifier. This selects a reporting representative
    and truncates the display while preserving all candidates in the audit.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    if (
        isinstance(nmse_margin, bool)
        or not isinstance(nmse_margin, Real)
        or not math.isfinite(nmse_margin)
        or nmse_margin < 0
    ):
        raise ValueError("nmse_margin must be finite and nonnegative")
    result = {
        "representative": None,
        "portfolio": [],
        "frontier": [],
        "aliases": {},
        "truncated": [],
        "pairs": [],
        "summaries": {},
        "reasons": {},
        "status": "no_valid_model",
        "training_events": [],
        "limited_event_count": True,
        "policy": {
            "limit": limit,
            "nmse_margin": nmse_margin,
            "minimum_improved_events": MIN_IMPROVED_EVENTS,
        },
    }
    valid = []
    reference = None
    for key in sorted(candidates):
        row = candidates[key]
        if type(row["valid"]) is not bool:
            raise ValueError("valid must certify hard validity as a boolean")
        if not row["valid"]:
            result["reasons"][key] = (
                row.get("invalid_reason") or row.get("reason") or "hard_invalid"
            )
            continue
        if not isinstance(row["hypothesis"], str) or not row["hypothesis"].strip():
            raise ValueError("valid candidates require a hypothesis")
        if type(row["complexity"]) is not int or row["complexity"] < 0:
            raise ValueError("complexity must be a nonnegative integer")
        realization = row.get("realization")
        if realization is not None and (
            not isinstance(realization, str) or not realization.strip()
        ):
            raise ValueError("realization must be a nonempty ID when supplied")
        events = row["events"]
        if not isinstance(events, Mapping):
            raise ValueError("events must be keyed by training event")
        _check_events(events)
        signature = {
            name: {k: v is not None for k, v in event["features"].items()}
            for name, event in events.items()
        }
        if reference is not None and reference != signature:
            raise ValueError(
                "Paired comparisons require the same events and feature applicability"
            )
        reference = signature
        valid.append(key)
        values = [
            v
            for event in events.values()
            for v in event["features"].values()
            if v is not None
        ]
        passed = sum(values)
        result["summaries"][key] = {
            "hypothesis": row["hypothesis"],
            "complexity": row["complexity"],
            "mean_nmse": math.fsum(event["nmse"] for event in events.values())
            / len(events)
            if events
            else None,
            "features_passed": passed,
            "features_assessed": len(values),
            "features_missed": len(values) - passed,
        }
    if not valid:
        return result
    if not reference:
        result["status"] = "no_training_evidence"
        result["reasons"].update(dict.fromkeys(valid, "no_training_evidence"))
        return result
    result["training_events"] = sorted(reference)
    result["limited_event_count"] = len(reference) < MIN_IMPROVED_EVENTS
    dominated_by = {k: [] for k in valid}
    for a, b in combinations(valid, 2):
        pair = _compare(a, b, candidates, nmse_margin)
        result["pairs"].append(pair)
        if pair["winner"] is not None:
            loser = b if a == pair["winner"] else a
            dominated_by[loser].append(pair["winner"])

    def rank(key: str) -> tuple:
        summary = result["summaries"][key]
        return (
            -summary["features_passed"],
            summary["mean_nmse"],
            summary["complexity"],
            key,
        )

    frontier = sorted((k for k in valid if not dominated_by[k]), key=rank)
    result["frontier"] = frontier
    for key, winners in dominated_by.items():
        if winners:
            result["reasons"][key] = "dominated_by " + ", ".join(winners)
    realizations: dict[str, str] = {}
    for key in frontier:
        realization = candidates[key].get("realization")
        if realization is not None:
            if realization in realizations:
                result["aliases"][key] = realizations[realization]
                result["reasons"][key] = (
                    "same_realization_as " + realizations[realization]
                )
                continue
            realizations[realization] = key
        if len(result["portfolio"]) < limit:
            result["portfolio"].append(key)
            result["reasons"][key] = "retained"
        else:
            result["truncated"].append(key)
            result["reasons"][key] = "portfolio_cap"
    result["representative"] = result["portfolio"][0]
    result["status"] = "truncated" if result["truncated"] else "selected"
    return result
