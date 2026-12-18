"""Clock-free, stochastic class counts for the Rozhok--DeGregori experiment D2."""

from __future__ import annotations

import functools

import numpy as np
from scipy.special import ndtr

from scripts import deg_simulation as sim

SCHEMES = ("geometric", "renewal", "reproductive", "reproductive-lag")
NAMES = ["total", "ge1", "ge2", "ge3", "ge4"]


@functools.lru_cache(maxsize=32)
def renewal(cycle: int) -> np.ndarray:
    """Growth, lineage turnover, neutral demographic noise and average clock lag.

    Cell clocks start at 2 immediately after division. Discount a complete
    cell cycle by the retention probability q that stabilizes the pool.
    The projection below uses the Perron eigenvectors of the age process.
    """
    if not 3 <= cycle <= 120:
        raise ValueError("Cycle must be between 3 and 120 weeks")
    lag = np.arange(2 * cycle + 2)
    p = ndtr((lag + 2 - cycle) * (8 / cycle))
    p[-1] = 1.0
    alive = np.r_[1.0, np.cumprod(1 - p[:-1])]
    length = lag + 1
    mass = alive * p
    lo, hi = 0.5, 1.0
    for _ in range(52):
        q = 0.5 * (lo + hi)
        if 2 * (mass @ (q**length)) > 1:
            hi = q
        else:
            lo = q
    duration = 2 * ((mass * length) @ (q**length))
    age = alive * q**lag
    age /= age.sum()
    value = np.zeros(len(p) + 1)
    for i in range(len(p) - 1, -1, -1):
        value[i] = q * (2 * p[i] + (1 - p[i]) * value[i + 1])
    value /= age @ value[:-1]
    # Variance of surviving reproductive value, conditional on division or rest.
    thin = q * (1 - q) * (2 * p * value[0] ** 2 + (1 - p) * value[1:] ** 2)
    divide = q**2 * p * (1 - p) * (2 * value[0] - value[1:]) ** 2
    delay = (value[:-1] * age) @ lag
    return np.array([1 / q - 1, 1 / duration, age @ (thin + divide), delay])


def coefficients(model: sim.Scenario, scheme: str, years: int) -> np.ndarray:
    """Deterministic coefficients by week. No stochastic clocks are retained."""
    if scheme not in SCHEMES or years < 1 or model.adult_cycle > 120:
        raise ValueError("Invalid scheme, duration or interval")
    weeks = sim.WEEKS * years
    cap = sim.capacity_curve(model, weeks)
    prior = np.r_[model.initial, cap[:-1]]
    cycle = 3 + (model.adult_cycle - 3) * (prior - model.initial) / (
        model.capacity - model.initial
    )
    table = np.stack(
        [renewal(i) for i in range(3, int(np.ceil(model.adult_cycle)) + 1)]
    )
    grid = np.arange(len(table)) + 3
    growth, turn, noise, lag = (np.interp(cycle, grid, t) for t in table.T)
    if scheme == "geometric":
        growth = 1 / cycle
        turn = 2 * growth / (1 + growth)
    if scheme in ("geometric", "renewal"):
        noise = 2 * growth / (1 + growth) ** 2
    t = np.arange(1, weeks + 1, dtype=float)
    if scheme == "reproductive-lag":
        t = np.maximum(0.0, t - lag)
    s = model.selection(t / sim.WEEKS)
    return np.column_stack([cap, growth, model.mutation * turn, noise, s])


def probabilities(delta: np.ndarray, variance: float) -> tuple[np.ndarray, np.ndarray]:
    """Match mean offspring 1+delta using the closest feasible variance on 0,1,2."""
    both = np.minimum(1.0, np.maximum(abs(delta), variance + delta**2))
    return (both - delta) * 0.5, (both + delta) * 0.5


def sample(
    model: sim.Scenario,
    scheme: str,
    n: int,
    seed: int,
    years: int = 100,
    *,
    founder: bool = False,
) -> np.ndarray:
    """Return n independent annual histories of total and four nested counts."""
    if n <= 0 or (founder and model.mutation):
        raise ValueError("Invalid replicate count or founder mutation")
    rng = np.random.default_rng(seed)
    pool = np.zeros((n, 2), dtype=np.int64)
    pool[:, 0] = model.initial - int(founder)
    pool[:, 1] = int(founder)
    panel = np.zeros((n, years + 1, len(NAMES)), dtype=np.int64)
    panel[:, 0, :2] = [model.initial, int(founder)]
    schedule = coefficients(model, scheme, years)
    for step, (cap, growth, hit, noise, s) in enumerate(schedule, 1):
        weights = (1 + s) ** np.arange(pool.shape[1])
        mass = (pool * weights).sum(axis=1, keepdims=True)
        if np.any(mass <= 0):
            raise ArithmeticError("Lost entire pool")
        delta = np.minimum(growth, cap * weights / mass - 1)
        death, birth = probabilities(delta, noise)
        pool -= rng.binomial(pool, death)
        pool += rng.binomial(pool, birth / (1 - death))
        if hit:
            move = rng.binomial(pool, hit)
            pool -= move
            pool[:, 1:] += move[:, :-1]
            if move[:, -1].any():
                pool = np.column_stack((pool, move[:, -1]))
        if step % sim.WEEKS == 0:
            size = min(pool.shape[1], len(NAMES))
            panel[:, step // sim.WEEKS, :size] = np.cumsum(pool[:, ::-1], 1)[:, ::-1][
                :, :size
            ]
    return panel
