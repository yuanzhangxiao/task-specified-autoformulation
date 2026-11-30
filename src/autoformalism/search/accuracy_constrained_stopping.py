"""Adopt a fit-saving policy under a separate forecast-accuracy requirement.

Calibration pairs frozen policies on independent tasks. The forecast estimand
is conditional on a model being returned. Policies must have the same return
condition by construction, so this conditional population is common to every
policy. Fit counts cover all tasks, including abstentions. Conditioning on the
number of returns gives an IID sample of the conditional forecast population.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite, log, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _vector(values: ArrayLike, n: int, name: str) -> NDArray:
    """Require a complete numeric column in the supplied order of task IDs."""
    vector = np.asarray(values)
    if vector.shape != (n,) or vector.dtype.kind not in "iuf":
        raise ValueError(f"{name} needs a numeric vector with one entry per task")
    return vector


def _product_upper(scaled: NDArray, log_inv_alpha: float) -> float:
    """Invert a one-sided product test for the mean on [-1, 1].

    At the true mean m<1, each factor 0.1 + 0.9*(1-D)/(1-m) is positive
    and has expectation one. Independence gives a unit-mean product. Markov
    bounds the probability of exceeding 1/alpha. The product increases in m,
    so inversion yields an upper bound; return the high bisection endpoint.
    When the true mean is one, all observations equal one almost surely.
    """
    if np.all(scaled == 1):
        return 1.0
    values, counts = np.unique(scaled, return_counts=True)
    numerator = 0.9 * (1 - values)
    high, low = 1.0, -1.0
    for _ in range(48):
        m = (low + high) / 2
        # A weighted sum excludes the cost of a BLAS worker pool.
        evidence = np.sum(counts * np.log(0.1 + numerator / (1 - m)))
        if evidence >= log_inv_alpha:
            high = m
        else:
            low = m
    return high


def _upper_mean(
    values: NDArray, cap: float, log_inv_alpha: float | None
) -> tuple[float | None, float | None]:
    """Upper confidence bound for IID differences in [-cap, cap]."""
    n = len(values)
    if n == 0:
        return None, None
    if cap == 0:
        return 0.0, 0.0 if log_inv_alpha is not None else None
    # Scaling first also avoids overflow in the sum and the sample variance.
    scaled = values / cap
    avg = float(scaled.mean())
    if log_inv_alpha is None:
        return avg * cap, None
    radius = sqrt(2 * log_inv_alpha / n)
    if n >= 2:
        term = log(2) + log_inv_alpha
        # Theorem 4 of Maurer & Pontil (2009), on a support of width two.
        bernstein = float(scaled.std(ddof=1)) * sqrt(2 * term / n) + (
            14 * term / (3 * (n - 1))
        )
        radius = min(radius, bernstein)
    return avg * cap, min(_product_upper(scaled, log_inv_alpha), avg + radius) * cap


def certify_fit_savings(
    *,
    task_ids: Sequence[str],
    losses: Mapping[str, ArrayLike],
    fits: Mapping[str, ArrayLike],
    reference: str,
    margins: Sequence[float],
    loss_cap: float,
    fit_cap: int,
    delta: float = 0.05,
    independent_calibration: bool = False,
) -> dict:
    """Select by lower bounded expected fit savings at each accuracy margin.

    Supply a paired numeric loss and fit-count column for every frozen policy.
    NaN marks a known abstention, and its task still needs a recorded fit count.
    A positive loss difference means the challenger worsens mean forecast
    loss; a positive saved-fit count means that it requests fewer fits.

    The forecast guarantee applies to the loss actually supplied. For raw NMSE
    the caller must justify a finite deployment bound, not the largest observed
    loss. The implementation never clips losses. Both the IID sample and equal
    population coverage are caller assumptions. When used on dependent folds,
    set independent_calibration=False to retain the reference policy.

    Allocate delta across both bounds, all challengers and both concentration
    methods plus the fixed-fraction product test. The resulting bounds cover all
    registered margins without another multiplicity charge. Deterministic ties in
    guaranteed fit savings select the lexicographically first policy.
    """
    if (
        not isinstance(reference, str)
        or reference not in losses
        or len(losses) < 2
        or losses.keys() != fits.keys()
        or any(not isinstance(name, str) or not name for name in losses)
    ):
        raise ValueError("Register paired loss and fit columns for every policy")
    if (
        not isfinite(loss_cap)
        or loss_cap < 0
        or type(fit_cap) is not int
        or not 0 <= fit_cap <= 2**53
        or not 0 < delta < 1
        or type(independent_calibration) is not bool
    ):
        raise ValueError("Invalid confidence declaration or population bounds")
    limits = tuple(float(margin) for margin in margins)
    if (
        not limits
        or len(set(limits)) != len(limits)
        or any(not isfinite(m) or m < 0 for m in limits)
    ):
        raise ValueError("Register distinct finite nonnegative accuracy margins")
    n = len(task_ids)
    if (
        isinstance(task_ids, (str, bytes))
        or any(not isinstance(key, str) or not key for key in task_ids)
        or len(set(task_ids)) != n
    ):
        raise ValueError("Supply one unique task ID per calibration unit")

    risks = {}
    counts = {}
    for name in losses:
        risk = _vector(losses[name], n, f"{name} loss")
        if np.any(np.isinf(risk) | (risk < 0) | (risk > loss_cap)):
            raise ValueError(f"Forecast loss exceeds population bounds for {name}")
        count = _vector(fits[name], n, f"{name} fits")
        if not np.isfinite(count).all() or np.any(
            (count < 0) | (count > fit_cap) | (count != np.floor(count))
        ):
            raise ValueError(f"Fit counts must be integers within bounds for {name}")
        risks[name] = risk.astype(float, copy=False)
        counts[name] = count.astype(float, copy=False)
    returned = ~np.isnan(risks[reference])
    if any(not np.array_equal(returned, ~np.isnan(risk)) for risk in risks.values()):
        raise ValueError("The policies must return a model on the same tasks")

    challengers = sorted(losses.keys() - {reference})
    methods = 3 if n >= 2 else 2
    comparisons = len(challengers) * 2
    log_inv_alpha = (
        log(comparisons * methods) - log(delta) if independent_calibration else None
    )
    estimates = {}
    for name in challengers:
        risk, upper = _upper_mean(
            risks[name][returned] - risks[reference][returned], loss_cap, log_inv_alpha
        )
        # Negating this upper bound gives a lower bound on fits saved.
        fit_excess, fit_upper = _upper_mean(
            counts[name] - counts[reference], fit_cap, log_inv_alpha
        )
        estimates[name] = {
            "mean_excess_nmse": risk,
            "upper_excess_nmse": upper,
            "mean_fits_saved": -fit_excess if fit_excess is not None else None,
            "lower_fits_saved": -fit_upper if fit_upper is not None else None,
        }

    n_returned = int(returned.sum())
    selections = []
    for margin in limits:
        eligible = [
            name
            for name, e in estimates.items()
            if e["upper_excess_nmse"] is not None
            and e["upper_excess_nmse"] <= margin
            and e["lower_fits_saved"] > 0
        ]
        if eligible:
            selected = max(
                eligible, key=lambda name: estimates[name]["lower_fits_saved"]
            )
            status = "certified_fit_savings"
        else:
            selected = reference
            if not n:
                status = "no_calibration_tasks"
            elif not independent_calibration:
                status = "descriptive_only"
            elif not n_returned:
                status = "no_returned_models"
            else:
                status = "insufficient_evidence"
        selections.append(
            {
                "margin": margin,
                "selected": selected,
                "status": status,
                "eligible": eligible,
            }
        )
    return {
        "reference": reference,
        "loss_cap": loss_cap,
        "fit_cap": fit_cap,
        "delta": delta,
        "independent_calibration": independent_calibration,
        "n_tasks": n,
        "n_returned": n_returned,
        "comparisons": estimates,
        "selections": selections,
    }
