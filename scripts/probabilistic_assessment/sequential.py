"""Two-panel e-values for one question fixed before either response panel.

A uses a direction-free likelihood. B can use normalized predictions learned on A.
Exclusions use likelihood ratios, never unadjusted posterior cutoffs.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import softmax

from scripts.constructed_assessment import review
from scripts.ordered_assessment import geometry

from . import evidence
from . import posterior as post


def update(prior: post.Prior, alpha: float, train, assess, a_dims, b_dims) -> dict:
    """Ordered e-tests robust to wrong alternative families under the stated nulls."""
    if not 0 < alpha < 1:
        raise ValueError("Require a single predeclared error budget")
    dims = [list(pair) for pair in (a_dims, b_dims)]
    if any(len(q) != 2 or any(type(n) is not int or n < 0 for n in q) for q in dims):
        raise ValueError("Expected two nonnegative comparison counts per panel")
    record = {
        "alpha": alpha,
        "dimensions": dims,
        "log_threshold": -math.log(alpha),
        "class_probabilities": dict.fromkeys((*post.KEYS[:3], "effect")),
        "log_e_against_none": None,
        "log_e_against_no_history": None,
        "depth": 0,
        "survive": ["N", "C", "H"],
    }
    if train is None or assess is None:
        return {**record, "reason": "numerical_failure"}
    if not any(a_dims) and not any(b_dims):
        return {**record, "reason": "no_matched_change"}
    totals = np.zeros(2)
    for panel, ns in zip((train, assess), dims, strict=True):
        if len(panel) != 2:
            raise ValueError("Expected two log factors")
        for i, (v, n) in enumerate(zip(panel, ns, strict=True)):
            if n == 0 and (v is None or v == 0):
                continue
            if not n or v is None or not math.isfinite(v):
                raise ValueError("Invalid likelihood or unsupported contrast")
            totals[i] += v
    x, z = totals
    log_pi = np.log(prior.masses)
    lc, lh = log_pi[1:]
    log_e = float(x + (np.logaddexp(lc, lh + z) - np.logaddexp(lc, lh)))
    prob = softmax(log_pi + np.array([0, x, x + z]))
    supported = bool(a_dims[1] or b_dims[1])
    depth = int(log_e >= record["log_threshold"])
    if depth and supported and z >= record["log_threshold"]:
        depth = 2
    return {
        **record,
        "log_e_against_none": log_e,
        "log_e_against_no_history": float(z) if supported else None,
        "depth": depth,
        "survive": record["survive"][depth:],
        "class_probabilities": {
            "none": float(prob[0]),
            "effect": float(min(1.0, prob[1] + prob[2])),
            "current_only": float(prob[1]) if supported else None,
            "history": float(prob[2]) if supported else None,
        },
        "reason": ("insufficient_evidence", "influence", "history")[depth],
    }


def assess(
    case, forecast: evidence.Forecast, response: np.ndarray, cfg: dict, statement: str
) -> dict:
    """Retain separate scientific actions and practical magnitudes for panel B."""
    outcome = evidence.evaluate(case, forecast, response, cfg)
    q = outcome["probability"]
    a = geometry.build(case.d.a, case.d.query)
    result = update(
        forecast.prior,
        cfg["alpha"],
        forecast.training,
        q.get("log_factors"),
        a.dimensions,
        outcome["dimensions"],
    )
    classes = result["class_probabilities"]
    interpreted = review.hypotheses(
        result["depth"], None, None, False, outcome["source"], outcome["target"]
    )["questions"][statement]
    interpreted.pop("reading_evidence", None)
    interpreted["conditional_probability"] = evidence.implications(classes)[statement]
    return {
        "question": statement,
        "assessment": interpreted,
        "registered": result,
        "training_log_factors": forecast.training,
        "independent_log_factors": q.get("log_factors"),
        "independent_sizes": outcome["sizes"],
        "independent_response_probabilities": {
            k: q.get("with_training", {}).get(k)
            for k in ("material", "material_history")
        },
        "graph_check": outcome["graph_check"],
        "independent_flags": outcome["flags"],
        "prior": outcome["prior"],
        "examples_from_independent_panel": outcome["illustration"],
    }
