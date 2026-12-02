"""Create whole-event insulin error profiles for two positive T2 equation terms."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from scripts import equation_shape_nomination as screen
from scripts import t2_conditional_insulin_fit as previous
from scripts import t2_saturating_meal_fit as shape

# Same curvature grid for the two dimensionless drivers. Zero is the linear law.
CURVATURES = np.array([0.0, 0.0625, 0.25, 1.0, 4.0, 16.0])
GAIN_FACTORS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 8, 16)
PARAMETERS = {"saturate_meal": "i_meal", "saturate_glucose": "i_glucose"}


def _gains(value: float, lower: float, upper: float) -> np.ndarray:
    """Include the incumbent, its neighborhood, and a grid spanning the full box."""
    return np.unique(
        np.clip(
            [value, *(value * f for f in GAIN_FACTORS), *np.linspace(lower, upper, 9)],
            lower,
            upper,
        )
    )


def nominate(parent: dict, fit_rows: Sequence[dict]) -> dict:
    """Score only registered fitting trajectories with autonomous glucose."""
    ids = [r["trajectory_id"] for r in fit_rows]
    ref = parent["reference"]
    if (
        parent.get("fit_source") != "simulated"
        or sorted(ids) != sorted(parent["fit_ids"])
        or sorted(ids) != sorted(ref["fit_ids"])
        or len(ids) < 2
        or len(set(ids)) != len(ids)
        or any(not i.startswith("train_") for i in ids)
    ):
        raise ValueError("Require the simulated-glucose parent and its fitting events")
    previous._validate(parent, "simulated")
    rows = sorted(fit_rows, key=lambda r: r["trajectory_id"])
    ids = [r["trajectory_id"] for r in rows]
    forcing, gp = previous._glucose(parent, rows, "simulated", ref["substeps"])
    drives = shape.Drives.prepare(parent, forcing, gp)
    targets = np.array([r["targets"]["I"] for r in rows])[:, 1:]
    p = parent["parameters"]
    profiles = {}
    spec = previous.model.base.parameter_spec("secretion")
    for arm, parameter in PARAMETERS.items():
        gains = _gains(p[parameter], *spec[parameter][1:])
        losses = np.empty((len(CURVATURES), len(gains), len(ids)))
        for i, b in enumerate(CURVATURES):
            for j, gain in enumerate(gains):
                ep = parent | {
                    "shape_arm": arm,
                    "curvature": float(b),
                    "parameters": p | {parameter: float(gain)},
                }
                whole = drives.insulin(ep, forcing, arm, b)
                err = whole[:, forcing.substeps :: forcing.substeps] - targets
                losses[i, j] = np.mean(err**2, axis=1)
        profiles[arm] = screen.TermProfile(CURVATURES, gains, losses, p[parameter])
    result = screen.nominate(ids, profiles)
    result["glucose_source"] = "simulated"
    result["screen_evaluations"] = sum(
        int(p.losses.shape[0] * p.losses.shape[1]) for p in profiles.values()
    )
    result["loss"] = "Mean squared insulin error after time zero, equal event weights."
    result["scope"] = (
        "Original shared parent parameters and glucose dynamics were fitted using "
        "all fitting schedules. Only the edited gain and curvature exclude the "
        "event used to score that profile. Whole-fold selection and omitted "
        "events are separate."
    )
    return result
