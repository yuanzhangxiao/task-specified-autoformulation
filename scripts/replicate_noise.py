"""Estimate measurement noise from two readings of the same realization."""

from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class ReplicateDesign:
    """Caller-supplied acquisition facts, never inferred from matching values."""

    reader_ids: tuple[str, str]
    same_realization: bool = False
    independent_centered_errors: bool = False
    equal_variance: bool = False
    forecast_fixed_before_measurement: bool = False

    def verified(self) -> bool:
        """Require distinct reader IDs and explicit confirmation of every fact."""
        ids = self.reader_ids
        return (
            isinstance(ids, tuple)
            and len(ids) == 2
            and all(isinstance(i, str) and i.strip() for i in ids)
            and ids[0].strip() != ids[1].strip()
            and self.same_realization is True
            and self.independent_centered_errors is True
            and self.equal_variance is True
            and self.forecast_fixed_before_measurement is True
        )


class Estimate(TypedDict):
    status: Literal["estimated", "no_replicates", "unverified_design"]
    estimated_noise_variance: float | None
    estimated_shared_second_moment: float | None


def estimate(
    forecast: ArrayLike,
    first: ArrayLike,
    second: ArrayLike | None = None,
    *,
    design: ReplicateDesign | None = None,
) -> Estimate:
    """Estimate mean sensor variance and mean squared shared forecast error.

    For aligned readings y_r = forecast + delta + e_r, assume e_1 and e_2
    independent and centered conditional on the same realization and forecast,
    with equal variances. The shared term includes any bias of the fixed
    forecast, e.g. parameter or solver error. Keep signed sample estimates to
    avoid upward bias near zero. No independence across times is needed for
    these moment identities, though dependence affects their precision.
    """
    if (
        second is None
        or not isinstance(design, ReplicateDesign)
        or not design.verified()
    ):
        return {
            "status": "no_replicates" if second is None else "unverified_design",
            "estimated_noise_variance": None,
            "estimated_shared_second_moment": None,
        }
    f, a, b = (np.asarray(x, dtype=float) for x in (forecast, first, second))
    if f.ndim != 1 or not f.size or f.shape != a.shape or a.shape != b.shape:
        raise ValueError("Require three aligned nonempty vectors")
    if not all(np.isfinite(x).all() for x in (f, a, b)):
        raise ValueError("Require finite readings and forecasts")
    with np.errstate(over="raise", invalid="raise"):
        return {
            "status": "estimated",
            "estimated_noise_variance": float(0.5 * np.mean((a - b) ** 2)),
            "estimated_shared_second_moment": float(np.mean((a - f) * (b - f))),
        }


def controls(seed: int) -> dict:
    """Couple five Gaussian experiments so the first reading is identical."""
    n = 50_000
    forecast = np.exp(-np.linspace(0.0, 4.0, n))
    v, w, r = np.random.default_rng(seed).standard_normal((3, n))
    first = forecast + v
    design = ReplicateDesign(
        reader_ids=("sensor_1", "sensor_2"),
        same_realization=True,
        independent_centered_errors=True,
        equal_variance=True,
        forecast_fixed_before_measurement=True,
    )
    mse = float(np.mean((first - forecast) ** 2))
    scenarios = []
    for q in (1.0, 0.75, 0.5, 0.25, 0.0):
        # delta and e_1 = v - delta are jointly Gaussian with zero covariance.
        # Their variances are q and 1-q. Reuse v exactly in every experiment.
        delta = q * v + np.sqrt(q * (1 - q)) * w
        second = forecast + delta + np.sqrt(1 - q) * r
        scenarios.append(
            {
                "noise_variance": 1 - q,
                "shared_second_moment": q,
                "first_reader_mse": mse,
                **estimate(forecast, first, second, design=design),
            }
        )
    return {
        "seed": seed,
        "pairs": n,
        "same_first_reader": True,
        "single_reader": {"first_reader_mse": mse, **estimate(forecast, first)},
        "scenarios": scenarios,
    }
