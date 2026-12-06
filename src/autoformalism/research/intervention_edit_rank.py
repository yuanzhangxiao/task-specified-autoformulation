"""Rank an additional input term using only the declared fitting interventions."""

from itertools import combinations_with_replacement
from math import fsum

import numpy as np

from autoformalism.research import intervention_input_routes as routes
from autoformalism.research import witness_memory_product as product
from autoformalism.research.isolated_input_nomination import active_on_intervals
from autoformalism.research.witness_quadratic_fit import Problem


def _gain_interval(events: list[dict]) -> dict | None:
    """Common gains that do not increase any included event's conditional loss."""
    if not events:
        return None
    endpoints = [2 * e["dot"] / e["norm"] for e in events]
    low = max(min(0.0, end) for end in endpoints)
    high = min(max(0.0, end) for end in endpoints)
    return {"low": low, "high": high, "zero_only": low == high}


def _summarize(events: dict) -> dict:
    """Predict each omitted event at a gain fitted to the other active events."""
    active = [key for key, event in events.items() if event["norm"] > 0]
    target = [events[key] for key in active if events[key]["target_intervention"]]
    for key in active:
        others = [events[k] for k in active if k != key]
        if not others:
            continue
        gain = fsum(e["dot"] for e in others) / fsum(e["norm"] for e in others)
        e = events[key]
        linear = 2 * gain * e["dot"]
        quadratic = gain**2 * e["norm"]
        delta = linear - quadratic
        eps = (
            64 * np.finfo(float).eps * max(1.0, e["base_nmse"], abs(linear), quadratic)
        )
        e.update(loo_gain=gain, decrease=delta, change="unchanged")
        if delta > eps:
            e["change"] = "improved"
        elif delta < -eps:
            e["change"] = "worsened"
    active_events = [events[key] for key in active]
    deltas = [e["decrease"] for e in active_events if e["decrease"] is not None]
    target_deltas = [e["decrease"] for e in target if e["decrease"] is not None]
    eligible = len(active) >= 2 and bool(target)
    return {
        "eligible": eligible,
        "reason": (
            "supported"
            if eligible
            else "fewer_than_two_informative_events"
            if len(active) < 2
            else "no_informative_isolated_target_event"
        ),
        "target_improved": sum(e["change"] == "improved" for e in target),
        "all_improved": sum(e["change"] == "improved" for e in active_events),
        "target_informative": len(target),
        "all_informative": len(active),
        "mean_decrease": fsum(deltas) / len(deltas) if deltas else None,
        "worst_decrease": min(deltas, default=None),
        "target_mean_decrease": fsum(target_deltas) / len(target_deltas)
        if target_deltas
        else None,
        "target_worst_decrease": min(target_deltas, default=None),
        "all_gain_interval": _gain_interval(active_events),
        "target_gain_interval": _gain_interval(target),
        "events": events,
    }


def rank_edits(
    problem: Problem,
    model: dict,
    feedback: float,
    decay: float,
    term: dict,
    *,
    target_input: str,
    previous_addition: dict | None = None,
) -> dict:
    """Rank centered products via direct, memory or input-change forcing.

    Freeze the inherited model (previously fitted to F) and only cross-validate
    the new gain. Each active event receives equal weight. Delta is the actual
    reduction in conditional rollout NMSE at that gain. This screen does not
    refit inherited coefficients or enforce fitting constraints.
    """
    names = problem.model["names"]
    previous = product.direct._pair_spec(problem, term)
    if not problem.events or any(
        not key.startswith("train_") for key in problem.events
    ):
        raise ValueError("Expected fitting events from the training split")
    if target_input not in names:
        raise ValueError("Target input must be a declared supplied signal")
    if (
        previous is None
        or model.get("kind") != "lag"
        or "added_input_product" in model
        or model.get("names") != names
        or model["target"] != problem.model["target"]
        or model.get("decay") != decay
        or not np.isfinite([feedback, decay]).all()
        or decay <= 0
        or any(
            model.get(k, {}).get(f) != previous[f]
            for k in ("quadratic", "quadratic_memory")
            for f in ("inputs", "centers")
        )
    ):
        raise ValueError("Inconsistent existing model, term or rates")
    matrix, coefs = product.family._structure(model, names)
    if not np.isclose(matrix[1] @ coefs, feedback, rtol=1e-12, atol=1e-14):
        raise ValueError("Feedback differs from the fitted equation")
    old_idx = [names.index(n) for n in previous["inputs"]]
    target_idx = names.index(target_input)
    other_idx = [i for i in range(len(names)) if i != target_idx]
    residuals, metadata = {}, {}
    for key, e in sorted(problem.events.items()):
        supplied = dict(zip(names, e.signals.T, strict=True))
        residual = (
            e.target - product.forecast(model, e.time, e.target[0], supplied)
        ) / problem.scale
        residuals[key] = residual
        # Same isolated-input diagnostic as the preceding intervention audit.
        isolated = (
            not np.any(np.ptp(e.signals[:, other_idx], axis=0))
            and np.any(
                e.signals[:, target_idx] != problem.initial_centers[target_input]
            )
            and not active_on_intervals(e.signals, old_idx, previous["centers"])
        )
        metadata[key] = {
            "base_nmse": float(np.mean(residual**2)),
            "target_intervention": bool(isolated),
        }

    candidates = []
    for pair in combinations_with_replacement(sorted(names), 2):
        if tuple(sorted(previous["inputs"])) == pair:
            continue
        spec = product.direct._pair_spec(problem, pair)
        for route in routes.ROUTES:
            events = {}
            for key, residual in residuals.items():
                e = problem.events[key]
                column = routes.unit_response(
                    e.time, e.signals, names, spec, feedback, decay, route
                )
                column = column / problem.scale
                norm = float(np.mean(column**2))
                dot = float(np.mean(column * residual))
                if not np.isfinite([norm, dot]).all():
                    raise ValueError("Nonfinite fitting intervention response")
                events[key] = metadata[key] | {
                    "norm": norm,
                    "dot": dot,
                    "loo_gain": None,
                    "decrease": None,
                    "change": "insufficient_support" if norm else "inactive",
                }
            row = _summarize(events)
            row.update(
                term=spec,
                route=route,
                previously_tested=bool(
                    previous_addition
                    and tuple(sorted(previous_addition["inputs"])) == pair
                    and previous_addition["route"] == route
                ),
            )
            candidates.append(row)

    def order(row: dict) -> tuple:
        # Scores are compared only among candidates eligible for nomination.
        scores = (
            (
                -row["target_improved"],
                -row["all_improved"],
                -row["worst_decrease"],
                -row["mean_decrease"],
            )
            if row["eligible"]
            else (0,) * 4
        )
        return (not row["eligible"], *scores, row["term"]["inputs"], row["route"])

    candidates.sort(key=order)
    for i, row in enumerate(candidates, 1):
        row["rank"] = i if row["eligible"] else None
    return {
        "target_input": target_input,
        "isolated_target_events": [
            k for k, e in metadata.items() if e["target_intervention"]
        ],
        "fitting_events": list(metadata),
        "candidates": candidates,
    }
