"""Independent synthetic ODE tasks for calibrating a finite search policy.

Each task shares one unknown rate and one true power across 11 events. The
synthetic acquisition measures x(0) exactly. All later measurements have
independent uniform errors in [-0.007, 0.007]. Candidate powers 1 and 3/2
share one coefficient across events. Some tasks have a true power of 5/4,
so the registered choices may both be wrong.

A check asks whether *any* k >= 0 reproduces all three fitting events within
0.015. Each open family gets a fixed grid of 48 k values on the intersection.
Each paid fit has the same nominal quota, even when its internal feasibility
check fails immediately. Costs are charged by the policy replay. Four new
events provide selection evidence; a separate four provide forecast scores.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOISE = 0.007
TOLERANCE = 0.015
GRID = np.linspace(0.0, 1.0, 48)
TIMES = np.arange(1, 9) / 8
SELECTION_EDGES = (0.001, 0.03, 0.2)
BATCH_SIZE = 256


@dataclass(frozen=True)
class _Events:
    """Rows are tasks, columns are events, final axis is positive observation time."""

    initial: np.ndarray
    times: np.ndarray
    observed: np.ndarray


def _flow(initial, times, k, power):
    """Exact positive solution of dx/dt = -k*x**power on these time grids."""
    if np.isscalar(power):
        if power == 1:
            return initial * np.exp(-k * times)
        return (initial ** (1 - power) + (power - 1) * k * times) ** (1 / (1 - power))
    offset = power - 1.0
    safe_offset = np.where(offset == 0, 1, offset)
    return np.where(
        offset == 0,
        initial * np.exp(-k * times),
        (initial ** (-safe_offset) + safe_offset * k * times) ** (-1 / safe_offset),
    )


def _bounds(events: _Events, power: float) -> tuple[np.ndarray, np.ndarray]:
    """Invert measurement bounds for k, then intersect across times and events."""
    lo_y, hi_y = events.observed - TOLERANCE, events.observed + TOLERANCE
    # The minimum possible concentration over our fixed acquisition exceeds 0.05.
    if np.any(lo_y <= 0):
        raise ValueError("Synthetic observation interval reached zero")
    if power == 1:
        lo = np.log(events.initial / hi_y) / events.times
        hi = np.log(events.initial / lo_y) / events.times
    else:
        offset = power - 1
        base = events.initial ** (-offset)
        lo = (hi_y ** (-offset) - base) / (offset * events.times)
        hi = (lo_y ** (-offset) - base) / (offset * events.times)
    # Expand intervals slightly when deciding whether they are disjoint.
    slack = 1e-12 * np.maximum(1, np.maximum(abs(lo), abs(hi)))
    return np.maximum(0, (lo - slack).max(axis=(1, 2))), (hi + slack).min(axis=(1, 2))


def _nmse(events: _Events, power: float, k: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Pooled squared forecast error divided by pooled observed variation after t=0."""
    y = events.observed[rows]
    yhat = _flow(events.initial[rows], events.times[rows], k[:, None, None], power)
    return np.mean((yhat - y) ** 2, axis=(1, 2)) / np.var(y, axis=(1, 2))


def _evaluate(
    power: float, fitting: _Events, selection: _Events, forecast: _Events
) -> list[dict]:
    """Qualify a shared coefficient, fit to training, and score two disjoint splits."""
    lo, hi = _bounds(fitting, power)
    rows = np.flatnonzero(lo <= hi)
    records = [
        {"check": "reject", "fit": "failed", "selection": None, "loss": None}
        for _ in lo
    ]
    if not len(rows):
        return records
    grid = lo[rows, None] + (hi[rows, None] - lo[rows, None]) * GRID
    prediction = _flow(
        fitting.initial[rows, None],
        fitting.times[rows, None],
        grid[:, :, None, None],
        power,
    )
    mse = np.mean((prediction - fitting.observed[rows, None]) ** 2, axis=(2, 3))
    fitted = grid[np.arange(len(rows)), mse.argmin(axis=1)]
    selection_loss = _nmse(selection, power, fitted, rows)
    forecast_loss = _nmse(forecast, power, fitted, rows)
    bins = np.searchsorted(SELECTION_EDGES, selection_loss, side="left")
    for index, label, score, loss in zip(
        rows, bins, selection_loss, forecast_loss, strict=True
    ):
        records[index] = {
            "check": "open",
            "fit": str(label),
            "selection": float(score),
            "loss": float(loss),
        }
    return records


def _batch(draws: np.ndarray) -> list[dict]:
    """Assign disjoint pre-drawn random numbers to task parameters and each event."""
    p_draw, k_draw, design_draw = draws[:, :3].T
    p = np.where(p_draw < 0.45, 1, np.where(p_draw < 0.90, 1.5, 1.25))
    k = 0.25 + 0.6 * k_draw
    wide = design_draw < 0.5
    events = draws[:, 3:].reshape(-1, 11, 1 + len(TIMES))
    u = events[:, :, 0]
    x0 = 0.35 + 1.65 * u
    x0[:, :3] = np.where(
        wide[:, None],
        np.array([0.35, 1.2, 2.0]) * (0.95 + 0.1 * u[:, :3]),
        0.95 + 0.1 * u[:, :3],
    )
    context = np.where(
        x0[:, :3].max(axis=1) / x0[:, :3].min(axis=1) >= 2, "wide", "narrow"
    )
    horizon = np.full_like(x0, 2.0)
    horizon[:, :3] = np.where(wide[:, None], 2.0, 0.3)
    time = horizon[:, :, None] * TIMES
    x0 = x0[:, :, None]
    y = _flow(x0, time, k[:, None, None], p[:, None, None])
    y += NOISE * (2 * events[:, :, 1:] - 1)
    fitting, selection, forecast = (
        _Events(x0[:, s], time[:, s], y[:, s])
        for s in (slice(None, 3), slice(3, 7), slice(7, 11))
    )
    simple = _evaluate(1.0, fitting, selection, forecast)
    extended = _evaluate(1.5, fitting, selection, forecast)
    return [
        {"context": str(c), "fits": {"simple": s, "extended": e}}
        for c, s, e in zip(context, simple, extended, strict=True)
    ]


def generate(seed: int, n: int) -> list[dict]:
    """Simulate n paired tasks. For a fixed seed, shorter runs are exact prefixes.

    Each output exposes the observable fitting design and the outcomes each
    action would reveal. A rejected family has null selection and forecast
    NMSE. Its terminal penalty, if needed, belongs to the registered policy
    objective. Only the policy evaluator may consume the forecast field.
    """
    if type(n) is not int or n < 0 or type(seed) is not int or seed < 0:
        raise ValueError("seed and task count must be nonnegative integers")
    rng = np.random.default_rng(seed)
    tasks = []
    width = 3 + 11 * (1 + len(TIMES))
    for start in range(0, n, BATCH_SIZE):
        count = min(BATCH_SIZE, n - start)
        tasks.extend(_batch(rng.random((count, width))))
    return tasks
