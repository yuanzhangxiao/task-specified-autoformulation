"""Minimum nonzero rank reservation for predeclared input questions.

The ordered rank score and its internal memory bonus never change. Remove
one winning rank at each scale before using any registered likelihood test.
"""

from __future__ import annotations

import math

from scripts.constructed_assessment import review
from scripts.ordered_assessment import geometry, ordered

from . import evidence, sequential


def _gate(
    resolution: int,
    capacity: int,
    available: bool,
    use_a: bool,
    eligible: bool,
    rank: int | None,
    log_e: float | None,
) -> dict:
    if not 0 < capacity < resolution or (
        eligible and (type(rank) is not int or not 1 <= rank <= capacity)
    ):
        raise ValueError("Invalid reference rank")
    # The split depends solely on input schedules. Never recover an unused
    # budget because of an adverse outcome, warning or numerical error.
    reserve = (1 if available else capacity) if use_a else 0
    retain = capacity - reserve if available else 0
    cutoff = math.log(resolution / reserve) if reserve else None
    witness = bool(eligible and available and rank <= retain)
    extra = bool(cutoff is not None and log_e is not None and log_e >= cutoff)
    return {
        "resolution": resolution,
        "original_capacity": capacity,
        "retained_capacity": retain,
        "log_threshold": cutoff,
        "rank_evidence": witness,
        "likelihood_evidence": extra,
        "passes": witness or extra,
    }


def combine(rank: dict, joint: dict, size: int) -> dict:
    """Allocate at most alpha to each ordered test. Require both to assert history."""
    grid = ordered.Grid(size, joint["alpha"])
    a, b = joint["dimensions"]
    level = rank["depth"]
    if level not in (0, 1, 2) or (level and not any(b)) or (level == 2 and not b[1]):
        raise ValueError("Missing comparison for rank decision")
    effect = _gate(
        size * size,
        grid.capacity * size,
        any(b),
        any(a),
        level > 0,
        rank.get("rank"),
        joint["log_e_against_none"],
    )
    history = _gate(
        size,
        grid.capacity,
        bool(b[1]),
        bool(a[1]),
        level == 2,
        rank.get("history_rank"),
        joint["log_e_against_no_history"],
    )
    depth = int(effect["passes"]) * (1 + int(history["passes"]))
    return {
        "depth": depth,
        "survive": list("NCH"[depth:]),
        "effect": effect,
        "history": history,
        "alpha": grid.alpha,
        "class_probabilities": joint["class_probabilities"],
    }


def assess(case, forecast, response, cfg, statement: str) -> dict:
    d = evidence.evaluate(case, forecast, response, cfg)
    likelihood = d["probability"]
    joint = sequential.update(
        forecast.prior,
        cfg["alpha"],
        forecast.training,
        likelihood.get("log_factors"),
        geometry.build(case.d.a, case.d.query).dimensions,
        d["dimensions"],
    )
    rule = combine(d["protected_ranks"], joint, cfg["size"])
    statements = review.hypotheses(
        rule["depth"], None, None, False, d["source"], d["target"]
    )
    claim = statements["questions"][statement]
    claim.pop("reading_evidence", None)
    claim["conditional_probability"] = evidence.implications(
        rule["class_probabilities"]
    )[statement]
    return {
        "question": statement,
        "assessment": claim,
        "registered": rule,
        "training_log_factors": forecast.training,
        "independent_log_factors": likelihood.get("log_factors"),
        "log_e_against_none": joint["log_e_against_none"],
        "log_e_against_no_history": joint["log_e_against_no_history"],
        "comparisons": joint["dimensions"],
        "original_rank": d["protected_ranks"],
        "independent_sizes": d["sizes"],
        "independent_response_probabilities": {
            k: likelihood.get("with_training", {}).get(k)
            for k in ("material", "material_history")
        },
        "graph_check": d["graph_check"],
        "independent_flags": d["flags"],
        "prior": d["prior"],
        "examples_from_independent_panel": d["illustration"],
    }
