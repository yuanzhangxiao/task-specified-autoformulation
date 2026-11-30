"""Enumerate a four-family ODE population and verify a paired policy certificate."""

from __future__ import annotations

import json
from itertools import product

import numpy as np

from autoformalism.search.accuracy_constrained_stopping import certify_fit_savings
from scripts.decision_calibration_tasks import _flow

POWERS = (1.0, 1.25, 1.5, 2.0)
TRUTHS = (*POWERS, 1.75)
RATES = (0.1, 0.2, 0.4)
POLICIES = ("fit_all", "first_fit", "stop_on_match")
SEED = 2026112904
CAPS = {"nmse": 24.0, "endpoint_mae": 2.0}
MARGINS = {"nmse": 0.001, "endpoint_mae": 0.01}


def choose(selection: list[float], policy: str) -> tuple[int, int]:
    """Expose selection scores in a fixed order, returning index and fit count."""
    if policy not in POLICIES or len(selection) != len(POWERS):
        raise ValueError("Unknown policy or incomplete four-family scores")
    count = len(selection)
    if policy == "first_fit":
        count = 1
    elif policy == "stop_on_match":
        count = next(
            (i for i, score in enumerate(selection, 1) if score <= 1e-14), count
        )
    return int(np.argmin(selection[:count])), count


def finite_population() -> list[dict]:
    """Compute every task's fitting, selection, and independent forecast outcomes."""
    selection_starts = np.array([[1.25], [1.65]])
    selection_times = np.array([0.25, 0.75, 1.25])
    forecast_starts = np.array([[0.5], [2.0]])
    forecast_times = np.array([0.25, 0.5])
    population = []
    for truth, k in product(TRUTHS, RATES):
        observed = _flow(1.0, 1.0, k, truth)
        selection_y = _flow(selection_starts, selection_times, k, truth)
        forecast_y = _flow(forecast_starts, forecast_times, k, truth)
        scores = []
        forecasts = []
        for p in POWERS:
            # Invert x(1) from a single fitting event, subject to the shared bounds.
            rate = -np.log(observed) if p == 1 else (observed ** (1 - p) - 1) / (p - 1)
            rate = np.clip(rate, 0.05, 0.5)
            prediction = _flow(selection_starts, selection_times, rate, p)
            scores.append(
                float(np.mean((prediction - selection_y) ** 2) / np.var(selection_y))
            )
            forecasts.append(_flow(forecast_starts, forecast_times, rate, p))
        outcomes = {}
        for policy in POLICIES:
            index, count = choose(scores, policy)
            residual = forecasts[index] - forecast_y
            outcomes[policy] = {
                "power": POWERS[index],
                "fits": count,
                "nmse": float(np.mean(residual**2) / np.var(forecast_y)),
                "endpoint_mae": float(np.abs(residual[:, -1]).mean()),
            }
        population.append({"truth": truth, "rate": k, "outcomes": outcomes})
    return population


def run(n: int = 262_144) -> dict:
    """Calibrate two frozen policies against fit-all, then audit by enumeration."""
    if type(n) is not int or n <= 0:
        raise ValueError("A positive calibration size is required")
    population = finite_population()
    draws = np.random.default_rng(SEED).integers(len(population), size=n)
    ids = [f"draw-{i}" for i in range(n)]
    all_fits = {
        p: np.array([row["outcomes"][p]["fits"] for row in population])
        for p in POLICIES
    }
    reference = "fit_all"
    results = {}
    eligible = set(POLICIES) - {reference}
    for metric, margin in MARGINS.items():
        losses = {
            p: np.array([row["outcomes"][p][metric] for row in population])
            for p in POLICIES
        }
        comparison = certify_fit_savings(
            task_ids=ids,
            losses={p: losses[p][draws] for p in POLICIES},
            fits={p: all_fits[p][draws] for p in POLICIES},
            reference=reference,
            margins=(margin,),
            loss_cap=CAPS[metric],
            fit_cap=len(POWERS),
            delta=0.05 / len(MARGINS),
            independent_calibration=True,
        )
        eligible.intersection_update(comparison["selections"][0]["eligible"])
        for p, record in comparison["comparisons"].items():
            record["mean_excess"] = record.pop("mean_excess_nmse")
            record["upper_excess"] = record.pop("upper_excess_nmse")
            record["exact_excess"] = float((losses[p] - losses[reference]).mean())
            record["exact_savings"] = float((all_fits[reference] - all_fits[p]).mean())
        results[metric] = comparison["comparisons"]
    selected = reference
    if eligible:
        selected = max(
            sorted(eligible), key=lambda p: results["nmse"][p]["lower_fits_saved"]
        )
    return {
        "population_size": len(population),
        "iid_draws": n,
        "seed": SEED,
        "powers": POWERS,
        "returns": "all tasks",
        "margins": MARGINS,
        "simultaneous_confidence": 0.95,
        "selected": selected,
        "comparisons": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
