"""Generate stable scalar-output ODEs with optional input-driven latent states.

For each selected source the grammar introduces one latent rate contribution,
with its own positive relaxation rate, signed forcing gain and shared initial
value. All declared inputs may also enter the target equation directly. For
fixed relaxation rates the whole-trajectory fit is a linear least-squares
problem. Inputs follow their declared piecewise-linear schedules.
"""

from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.signal import lfilter

from autoformalism.research.public_signal_equations import _events, _signals, _time


def families(names: list[str], max_latents: int = 2) -> list[tuple[str, ...]]:
    """Enumerate zero through max_latents hidden states with one source each."""
    if len(set(names)) != len(names) or max_latents < 0:
        raise ValueError(
            "expected distinct supplied names and a nonnegative state bound"
        )
    return [
        drivers
        for size in range(max_latents + 1)
        for drivers in combinations_with_replacement(sorted(names), size)
    ]


@lru_cache(maxsize=4096)
def _step(p: float, other: float, h: float) -> np.ndarray:
    """Exact two-filter response with one input value and slope per interval."""
    block = np.array(
        [
            [-p, 1.0, 0.0, 0.0],
            [0.0, -other, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    return expm(block * h)


def _advance(decay: np.ndarray, forcing: np.ndarray) -> np.ndarray:
    """Advance a zero-initial affine recursion for one or several columns."""
    initial = np.zeros_like(forcing[:1])
    if len(decay) == 1:
        tail = lfilter([1.0], [1.0, -decay[0]], forcing, axis=0)
    else:
        tail = np.empty_like(forcing)
        previous = initial[0]
        for i, (factor, feed) in enumerate(zip(decay, forcing, strict=True)):
            previous = tail[i] = factor * previous + feed
    return np.concatenate((initial, tail))


def _design(t, x, driver_indices, rates):
    """Return unit-coefficient rollout columns, valid also for repeated poles."""
    h = np.diff(t)
    if np.allclose(h, h[0], rtol=1e-12, atol=0.0):
        durations, inverse = [h.mean()], [0]
    else:
        durations, inverse = np.unique(h, return_inverse=True)
    levels = np.column_stack([np.ones(len(t)), x])
    slopes = np.diff(levels, axis=0) / h[:, None]
    p = rates[0]

    def transitions(first, second):
        return np.stack([_step(first, second, dt) for dt in durations])[inverse]

    # The second row integrates a forcing level and slope with one decay.
    m = transitions(p, p)
    direct = _advance(
        m[:, 1, 1], m[:, 1, 2, None] * levels[:-1] + m[:, 1, 3, None] * slopes
    )
    latent, initials = [], []
    elapsed = t - t[0]
    for idx, pole in zip(driver_indices, rates[1:], strict=True):
        m = transitions(p, pole)
        u = levels[:-1, idx + 1]
        slope = slopes[:, idx + 1]
        z = _advance(m[:, 1, 1], m[:, 1, 2] * u + m[:, 1, 3] * slope)
        latent.append(
            _advance(
                m[:, 0, 0], m[:, 0, 1] * z[:-1] + m[:, 0, 2] * u + m[:, 0, 3] * slope
            )
        )
        gap = abs(p - pole)
        response = elapsed if gap == 0 else -np.expm1(-gap * elapsed) / gap
        initials.append(np.exp(-min(p, pole) * elapsed) * response)
    return np.column_stack([direct, *latent, *initials])


def fit(
    rows: list[dict],
    target: str,
    drivers: tuple[str, ...],
    *,
    max_nfev: int = 36,
    starts: int = 3,
) -> dict:
    """Fit one graph by variable projection across equally weighted training events."""
    if not rows or min(max_nfev, starts) < 1:
        raise ValueError("training rows and positive fitting budgets are required")
    names = sorted(rows[0]["supplied"])
    if not set(drivers) <= set(names):
        raise ValueError("every latent driver must be a declared supplied channel")
    indices = [names.index(name) for name in drivers]
    events = _events(rows, target, names)
    center = float(np.mean([e.target[0] for e in events]))
    x_center = np.mean([e.signals[0] for e in events], axis=0)
    data = [
        (e.time, e.signals - x_center, e.target, 1 / np.sqrt(len(e.time)))
        for e in events
    ]
    span = max(t[-1] - t[0] for t, _, _, _ in data)
    dt = np.median(np.concatenate([np.diff(t) for t, _, _, _ in data]))
    scale = max(float(np.std(np.concatenate([e.target for e in events]))), 1e-12)
    lo, hi = 0.05 / span, 10.0 / dt

    def profile(log_rates):
        rates = np.exp(log_rates)
        matrices, observations = [], []
        for t, x, y, weight in data:
            fixed = center + (y[0] - center) * np.exp(-rates[0] * (t - t[0]))
            matrices.append(_design(t, x, indices, rates) * weight)
            observations.append((y - fixed) * weight)
        matrix = np.vstack(matrices)
        observed = np.concatenate(observations)
        norms = np.linalg.norm(matrix, axis=0)
        norms[norms == 0] = 1.0
        gains = np.linalg.lstsq(matrix / norms, observed, rcond=1e-10)[0] / norms
        return (matrix @ gains - observed) / scale, gains

    best = None
    runs = []
    anchors = np.geomspace(0.3 / span, 1.0 / dt, starts + 2)[1:-1]
    factors = np.geomspace(0.5, 2.0, 1 + len(drivers)) if drivers else np.ones(1)
    for i, anchor in enumerate(anchors):
        initial = np.clip(anchor * np.roll(factors, i), lo, hi)
        result = least_squares(
            lambda v: profile(v)[0],
            np.log(initial),
            bounds=(np.log(lo), np.log(hi)),
            max_nfev=max_nfev,
        )
        residual, gains = profile(result.x)
        loss = float(residual @ residual / len(events))
        runs.append(
            {"train_nmse": loss, "nfev": int(result.nfev), "status": int(result.status)}
        )
        if best is None or loss < best[0]:
            best = (loss, np.exp(result.x), gains)
    loss, rates, gains = best
    start = len(names) + 1
    return {
        "target": target,
        "names": names,
        "drivers": list(drivers),
        "target_center": center,
        "input_centers": x_center.tolist(),
        "rates": rates.tolist(),
        "offset": float(gains[0]),
        "direct_gains": gains[1:start].tolist(),
        "latent_gains": gains[start : start + len(drivers)].tolist(),
        "latent_initials": gains[start + len(drivers) :].tolist(),
        "train_nmse": loss,
        "n_parameters": len(rates) + len(gains),
        "runs": runs,
    }


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Forecast from the measured target initial and allowed input schedules."""
    names = model["names"]
    if (
        set(supplied) != set(names)
        or model["target"] in supplied
        or not np.isfinite(initial)
    ):
        raise ValueError(
            "forecast requires its declared supplied channels and a finite initial"
        )
    rates = np.asarray(model["rates"], float)
    if not np.isfinite(rates).all() or np.min(rates) <= 0:
        raise ValueError("relaxation rates must be finite and positive")
    t = _time(time)
    x = _signals(supplied, names, t) - np.asarray(model["input_centers"])
    indices = [names.index(s) for s in model["drivers"]]
    gains = np.array(
        [
            model["offset"],
            *model["direct_gains"],
            *model["latent_gains"],
            *model["latent_initials"],
        ]
    )
    center = model["target_center"]
    fixed = center + (initial - center) * np.exp(-rates[0] * (t - t[0]))
    y = fixed + _design(t, x, indices, rates) @ gains
    if not np.isfinite(y).all():
        raise FloatingPointError("nonfinite target forecast")
    return y
