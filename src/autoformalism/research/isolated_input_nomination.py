"""Nominate one extra direct input term from errors on fitting interventions."""

from itertools import combinations_with_replacement

import numpy as np

from autoformalism.research import witness_memory_product as product
from autoformalism.research.witness_quadratic_fit import Problem


def active_on_intervals(signals: np.ndarray, indices: list[int], centers: list) -> bool:
    """Is the centered product nonzero anywhere on the linear input interpolant?"""
    centered = signals[:, indices] - centers
    nonzero_factor = (centered[:-1] != 0) | (centered[1:] != 0)
    return bool(nonzero_factor.all(axis=1).any())


def nominate(
    problem: Problem,
    model: dict,
    scalar_model: dict,
    feedback: float,
    decay: float,
    term: dict,
) -> dict:
    """Rank direct products by the loss a single shared gain can recover locally.

    Use fitting events where the inherited nonlinear forcing is identically zero
    and the fitted model has larger whole-event error than its scalar parent.
    The projection holds the incumbent coefficients fixed and omits fitting
    constraints. It nominates a term for joint constrained refitting.
    """
    names = problem.model["names"]
    if not problem.events or any(not k.startswith("train_") for k in problem.events):
        raise ValueError("Expected the training events used for this fit")
    previous = product.direct._pair_spec(problem, term)
    if (
        previous is None
        or model.get("names") != names
        or model.get("decay") != decay
        or not np.isfinite(decay)
        or decay <= 0
        or model["target"] != problem.model["target"]
        or scalar_model["target"] != model["target"]
        or any(
            model.get(k, {}).get(field) != previous[field]
            for k in ("quadratic", "quadratic_memory")
            for field in ("inputs", "centers")
        )
    ):
        raise ValueError("Inconsistent existing model, term or decay")
    matrix, coefs = product.family._structure(model, names)
    if not np.isclose(matrix[1] @ coefs, feedback, rtol=1e-12, atol=1e-14):
        raise ValueError("Feedback differs from the fitted equation")
    indices = [names.index(n) for n in previous["inputs"]]
    evidence, residuals = {}, {}
    eps = 64 * np.finfo(float).eps
    for key, event in sorted(problem.events.items()):
        supplied = dict(zip(names, event.signals.T, strict=True))
        args = (event.time, float(event.target[0]), supplied)
        residual = event.target - product.forecast(model, *args)
        scalar_error = event.target - product.forecast(scalar_model, *args)
        nmse = float(np.mean((residual / problem.scale) ** 2))
        parent_nmse = float(np.mean((scalar_error / problem.scale) ** 2))
        active = active_on_intervals(event.signals, indices, previous["centers"])
        if not active and nmse > parent_nmse + eps * max(1.0, nmse, parent_nmse):
            residuals[key] = residual
        evidence[key] = {
            "previous_forcing_active": active,
            "nmse": nmse,
            "scalar_nmse": parent_nmse,
            "used": key in residuals,
        }

    scored = []
    for pair in combinations_with_replacement(sorted(names), 2):
        if tuple(sorted(previous["inputs"])) == pair:
            continue
        spec = product.direct._pair_spec(problem, pair)
        dot, norm, active_events = 0.0, 0.0, []
        for key, residual in residuals.items():
            e = problem.events[key]
            if not active_on_intervals(
                e.signals, [names.index(n) for n in pair], spec["centers"]
            ):
                continue
            column = product.direct._product_column(
                e.time, e.signals, feedback, names, spec
            )
            weight = 1 / (len(e.time) * problem.scale**2 * len(residuals))
            dot += float(column @ residual) * weight
            norm += float(column @ column) * weight
            active_events.append(key)
        gain = dot / norm if norm > 0 else 0.0
        scored.append(
            {
                "term": spec,
                "active_events": active_events,
                "gain": gain,
                "projected_nmse_decrease": gain * dot,
            }
        )
    scored.sort(
        key=lambda row: (-row["projected_nmse_decrease"], row["term"]["inputs"])
    )
    mean_loss = np.mean([evidence[k]["nmse"] for k in residuals]) if residuals else 0.0
    supported = scored and scored[0]["projected_nmse_decrease"] > eps * max(
        1.0, mean_loss
    )
    return {
        "selected": scored[0]["term"] if supported else None,
        "events": list(residuals),
        "event_evidence": evidence,
        "candidates": scored,
    }
