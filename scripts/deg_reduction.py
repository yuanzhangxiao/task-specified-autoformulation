"""Experiment D. Select compressed ODEs on synthetic stem-cell trajectories."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import expit, gammainc

from scripts import deg_simulation as sim

DEPTHS = ("poisson", 1, 2, 3, 4, 6, 8)
MUTATION_GRID = (0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.45, 1.6)
SELECTION_GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
TOLERANCE = 0.01  # One percentage point within best validation RMSE.
STEPS = 8


def integrate(x: np.ndarray, steps: int) -> np.ndarray:
    """Cumulative quadrature in years on the last axis."""
    return cumulative_trapezoid(x, dx=1 / steps, axis=-1, initial=0)


def predict(
    scenarios: tuple[sim.Scenario, ...],
    depth: int | str,
    variable_cycle: bool,
    gains: np.ndarray,
    steps: int = STEPS,
) -> np.ndarray:
    """Normalized ODE solutions, indexed by gain, setting, age and threshold.

    Integrating factors give q_k=exp(-U)*lambda**k/k! for k<K. The terminal
    class retains incoming mutations. Unlimited depth admits Poisson closure.
    """
    if depth not in DEPTHS or steps < 1 or gains.ndim != 2 or gains.shape[1] != 2:
        raise ValueError("Invalid depth, integration steps or gains")
    if not np.isfinite(gains).all() or (gains < 0).any():
        raise ValueError("Gains must be finite and nonnegative")
    age = np.arange(sim.HORIZON * steps + 1) / steps
    capacity_fraction = expit(0.007 * sim.WEEKS * age + np.log(0.03 / 0.97))
    progress = (capacity_fraction - 0.03) / 0.97 if variable_cycle else 1.0
    cycles = np.stack(
        [3 + (s.adult_cycle - 3) * progress + np.zeros_like(age) for s in scenarios]
    )
    mutation = np.array([s.mutation for s in scenarios])[:, None]
    selection = np.stack([s.selection(age) for s in scenarios])
    u = gains[:, 0, None, None] * 2 * sim.WEEKS * mutation / cycles
    v = gains[:, 1, None, None] * sim.WEEKS * np.log1p(selection)
    cumulative = integrate(v, steps)
    intensity = np.exp(cumulative) * integrate(u * np.exp(-cumulative), steps)
    if depth == "poisson":
        return gammainc(np.arange(1, 5), intensity[..., ::steps, None])
    mass = np.exp(-integrate(u, steps))
    bins = [mass[..., ::steps]]
    for k in range(1, depth):
        mass = mass * intensity / k
        bins.append(mass[..., ::steps])
    last = np.exp(depth * cumulative) * integrate(
        u * mass * np.exp(-depth * cumulative), steps
    )
    bins.append(last[..., ::steps])
    q = np.stack(bins, axis=-1)
    tails = np.cumsum(q[..., ::-1], axis=-1)[..., ::-1]
    pred = np.zeros((*q.shape[:-1], 4))
    pred[..., : min(4, depth)] = tails[..., 1:5] / tails[..., 0:1]
    return pred


def fractions(
    data: dict[str, np.ndarray], scenarios: tuple[sim.Scenario, ...]
) -> np.ndarray:
    """Compute fractions per replicate before averaging across individuals."""
    runs = np.stack([data[model.name] for model in scenarios])
    if np.any(runs[..., 0] <= 0) or np.any(np.diff(runs, axis=-1) > 0):
        raise ValueError("Invalid simulated pool or non-nested counts")
    return runs[..., 1:] / runs[..., :1]


def rmse(delta: np.ndarray) -> np.ndarray:
    """Pool the errors over settings, annual ages and nested driver fractions."""
    return np.sqrt(np.mean(delta**2, axis=(-3, -2, -1)))


def forecast(
    settings: tuple[sim.Scenario, ...], fit: dict, steps: int = STEPS
) -> np.ndarray:
    """Apply one frozen candidate."""
    return predict(
        settings, fit["K"], fit["variable_cycle"], np.array([fit["gains"]]), steps
    )[0]


def search(train: np.ndarray, validation: np.ndarray) -> dict:
    """Fit each structure on training only. Prefer fewer states within tolerance."""
    fits = []
    for depth, variable, selection in itertools.product(
        DEPTHS, (False, True), (False, True)
    ):
        grid = np.array(
            list(
                itertools.product(
                    MUTATION_GRID, SELECTION_GRID if selection else (0.0,)
                )
            )
        )
        errors = rmse(predict(sim.TRAIN, depth, variable, grid) - train)
        i = int(np.argmin(errors))
        fit = {
            "K": depth,
            "dimension": 1 if depth in ("poisson", 1) else 2,
            "variable_cycle": variable,
            "selection": selection,
            "gains": grid[i].tolist(),
            "train_rmse": float(errors[i]),
        }
        fit["validation_rmse"] = float(rmse(forecast(sim.VALIDATION, fit) - validation))
        fits.append(fit)
    cutoff = min(f["validation_rmse"] for f in fits) + TOLERANCE
    candidates = (i for i, f in enumerate(fits) if f["validation_rmse"] <= cutoff)

    def priority(i: int) -> tuple[int, float, int]:
        return (fits[i]["dimension"], fits[i]["validation_rmse"], i)

    return {"winner": min(candidates, key=priority), "models": fits, "cutoff": cutoff}


def first_crossing(y: np.ndarray, level: float = 0.1) -> int | None:
    """First annual census at or above the threshold, or censored through age 100."""
    ix = np.flatnonzero(y >= level)
    return int(ix[0]) if len(ix) else None


def timing(y: np.ndarray) -> list[int | None]:
    """Cohort timing for ≥1 through ≥4 drivers."""
    return [first_crossing(z) for z in y.T]


def evaluate(fit: dict, individual: np.ndarray) -> dict:
    """Compare cohort means, distribution, timing and perturbation responses."""
    prediction = forecast(sim.TEST, fit)
    observed = individual.mean(axis=1)
    delta = prediction - observed
    # Tail differences recover errors in five mutually exclusive bins 0,1,2,3,4+.
    tv = 0.5 * np.abs(np.diff(delta, axis=-1, prepend=0.0, append=0.0)).sum(axis=-1)
    rows = {}
    for i, model in enumerate(sim.TEST):
        results = {
            "rmse": float(np.sqrt(np.mean(delta[i] ** 2))),
            "rmse_ge1_to_ge4": np.sqrt(np.mean(delta[i] ** 2, axis=0)).tolist(),
            "mean_tv": float(tv[i].mean()),
            "reference_t10": timing(observed[i]),
            "predicted_t10": timing(prediction[i]),
            "reference_ge1_at80": float(observed[i, 80, 0]),
            "mean_mcse_ge1": float(
                individual[i, :, :, 0].std(axis=0, ddof=1).mean()
                / np.sqrt(individual.shape[1])
            ),
        }
        if i:
            results["contrast_rmse_vs_shift50"] = float(
                np.sqrt(np.mean((delta[i] - delta[0]) ** 2))
            )
            results["mean_ge1_reference_change"] = float(
                (observed[i, :, 0] - observed[0, :, 0]).mean()
            )
            results["mean_ge1_predicted_change"] = float(
                (prediction[i, :, 0] - prediction[0, :, 0]).mean()
            )
        rows[model.name] = results
    return {
        "rmse": float(rmse(delta)),
        "mean_tv": float(tv.mean()),
        "scenarios": rows,
        "max_quadrature_change": float(
            np.abs(prediction - forecast(sim.TEST, fit, 2 * STEPS)).max()
        ),
    }


def branching(model: sim.Scenario, years: int) -> float:
    """Single-founder extinction approximation via independent binary offspring.

    Replace division timers with a geometric clock and use deterministic niche
    size. Ignore the rare mutant family's effect on mean fitness and capacity.
    """
    if years < 0 or model.mutation:
        raise ValueError("Use a nonnegative endpoint with recurrent hits off")
    weeks = years * sim.WEEKS
    size = sim.capacity_curve(model, weeks).astype(float)
    prior = np.r_[model.initial, size][:-1]
    d = 1 / (
        3
        + (model.adult_cycle - 3)
        * (prior - model.initial)
        / (model.capacity - model.initial)
    )
    birth_effect = model.selection(np.arange(1, weeks + 1) / sim.WEEKS)
    r = np.minimum(1.0, (1 + birth_effect) * size / ((1 + d) * prior))
    q = 0.0
    for division, survival in zip(d[::-1], r[::-1], strict=True):
        f = 1 - survival + survival * q
        q = (1 - division) * f + division * f * f
    return float(q)


def extinction(records: dict[str, np.ndarray], assay: tuple[sim.Scenario, ...]) -> dict:
    """Wilson 95% intervals for tagged founder loss with recurrent hits disabled."""
    estimates = {}
    for model in assay:
        name = model.name
        values = records[name]
        n = len(values)
        estimates[name] = {}
        for age in (1, 10, 50, 100):
            x = int(np.sum(values[:, age, 1] == 0))
            p = x / n
            z = 1.959964
            center = (x + z * z / 2) / (n + z * z)
            radius = z * np.sqrt(n * p * (1 - p) + z * z / 4) / (n + z * z)
            estimates[name][str(age)] = {
                "branching": branching(model, age),
                "lost": x,
                "n": n,
                "probability": p,
                "interval": [float(center - radius), float(center + radius)],
            }
    return estimates


def run(root: Path, repeats: int, founders: int, test: bool = False) -> dict:
    """Fit, lock and optionally execute the independent held-out evaluation."""
    if repeats < 2 or founders < 1:
        raise ValueError("Need multiple seeds and a positive founder sample")
    lockfile = root / "locked.json"
    if test and not lockfile.exists():
        raise ValueError("Run selection before requesting test")
    train = sim.panel(root, "train", sim.TRAIN, repeats)
    val = sim.panel(root, "validation", sim.VALIDATION, repeats)
    design = {
        "repeats": repeats,
        "founders": founders,
        "ode_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {
            key: hashlib.sha256((root / f"{key}.csv").read_bytes()).hexdigest()
            for key in ("train", "validation")
        },
    }
    if lockfile.exists():
        locked = json.loads(lockfile.read_text())
        if locked["design"] != design:
            raise ValueError("Changed fit design, source or training data")
    else:
        locked = search(
            fractions(train, sim.TRAIN).mean(axis=1),
            fractions(val, sim.VALIDATION).mean(axis=1),
        )
        locked["design"] = design
        sim.lock(lockfile, locked)
    winner = locked["winner"]
    if test:
        reference = sim.panel(root, "test", sim.TEST, repeats)
        observations = fractions(reference, sim.TEST)
        scores = [evaluate(fit, observations) for fit in locked["models"]]
        sim.lock(root / "test.json", {"models": scores, "winner": winner})
        assay = tuple(
            replace(x, mutation=0.0) for x in (sim.SHIFT, sim.FIXED, sim.NEUTRAL)
        )
        records = sim.panel(root, "founder", assay, founders, founder=True)
        sim.lock(root / "extinction.json", extinction(records, assay))
    return locked["models"][winner]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=sim.ROOT)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--founders", type=int, default=500)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.repeats, args.founders, args.test)))
