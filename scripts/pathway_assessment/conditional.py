"""Conditional reconstruction of an observed rate in omitted training events.

All measured arguments, including targets, are diagnostic inputs. No generated
trajectory or forecast is evaluated by this module. A fold never uses its
omitted event to choose a variable, grid, start, coefficient or time scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from scripts.protected_rehearsal.nominate import filtered

ARMS = ("current", "regulator_history", "other_history")


@dataclass(frozen=True)
class Panel:
    times: np.ndarray
    signals: dict[str, np.ndarray]
    response: np.ndarray
    regulator: str

    def __post_init__(self):
        n = len(self.times)
        if (
            n < 3
            or self.times.shape != (n,)
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) <= 0)
            or self.response.ndim != 2
            or self.response.shape[1] != n
            or not np.isfinite(self.response).all()
            or self.regulator not in self.signals
            or any(
                x.shape != self.response.shape or not np.isfinite(x).all()
                for x in self.signals.values()
            )
        ):
            raise ValueError("Need finite events on one strictly increasing clock")

    def rows(self, selection: np.ndarray) -> Panel:
        return Panel(
            self.times,
            {k: x[selection] for k, x in self.signals.items()},
            self.response[selection],
            self.regulator,
        )


@dataclass(frozen=True)
class Law:
    driver: str
    tau: float
    initial: float | None
    gate: str | None
    half: float | None
    offset: float
    gain: float
    train_mse: float


def _waves(panel: Panel, driver: str, tau: np.ndarray, start: float) -> np.ndarray:
    if np.all(tau == 0):
        return panel.signals[driver][:, 1:].reshape(-1, 1)
    t = panel.times
    base = start * np.exp(-(t[1:] - t[0])[:, None] / tau)
    return np.vstack(
        [filtered(tau, np.diff(t), x)[1:] + base for x in panel.signals[driver]]
    )


def _gate(panel: Panel, name: str | None, half: np.ndarray) -> np.ndarray:
    if name is None:
        return np.ones((panel.response[:, 1:].size, 1))
    x = panel.signals[name][:, 1:].reshape(-1, 1)
    if (x < 0).any():
        raise ValueError("Saturating multiplier out of domain")
    return x / (x + half)


def _scores(q: np.ndarray, f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minimum two-column SSE on a product grid via weighted centering.

    Each fit is y ~ a*q + b*q*f. Remove the q component of q*f, then
    project y on the two orthogonal columns. Guard degenerate columns.
    """
    f = f - f.mean(axis=0)
    f = f / np.maximum(np.max(np.abs(f), axis=0), np.finfo(float).tiny)
    qq = q * q
    s = qq.sum(axis=0)
    if (s <= 0).any():
        raise ValueError("Zero multiplier")
    v = y @ q
    u = f.T @ qq
    w = (f * f).T @ qq
    norm2 = w - u**2 / s
    dot = f.T @ (y[:, None] * q) - u * (v / s)
    gain = np.divide(dot**2, norm2, out=np.zeros_like(dot), where=norm2 > 1e-10 * w)
    return np.maximum(0, y @ y - v**2 / s - gain)


def _pick(
    panel: Panel, drivers: dict[str, np.ndarray], gates: dict[str | None, np.ndarray]
) -> Law:
    y = panel.response[:, 1:].ravel()
    waves, rows, multipliers, cols = [], [], [], []
    for driver, taus in drivers.items():
        start = float(np.median(panel.signals[driver][:, 0]))
        waves.append(_waves(panel, driver, taus, start))
        rows.extend((driver, float(t), start if t else None) for t in taus)
    for name, halves in gates.items():
        multipliers.append(_gate(panel, name, halves))
        cols.extend((name, None if name is None else float(h)) for h in halves)
    f = np.column_stack(waves)
    q = np.column_stack(multipliers)
    score = _scores(q, f, y)
    i, j = np.unravel_index(score.argmin(), score.shape)
    design = np.column_stack([q[:, j], q[:, j] * f[:, i]])
    a, b = np.linalg.lstsq(design, y, rcond=None)[0]
    mse = np.mean((design @ [a, b] - y) ** 2)
    return Law(*rows[i], *cols[j], float(a), float(b), float(mse))


def _refine(grid: np.ndarray, selected: float | None) -> np.ndarray:
    if selected is None or len(grid) == 1:
        return grid
    i = int(np.argmin(abs(grid - selected)))
    return np.unique(
        np.r_[
            selected,
            np.geomspace(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)], 17),
        ]
    )


def fit(panel: Panel, *, size: int = 33) -> dict[str, Law]:
    """Search all driver and multiplier pairs. Refine the best pair in each arm."""
    if size < 3 or not len(panel.response):
        raise ValueError("Need fitting events and at least three grid points")
    tau = np.geomspace(np.diff(panel.times).min() / 4, 2 * np.ptp(panel.times), size)
    drivers = {k: v for k, v in panel.signals.items() if np.ptp(v) > 0}
    if panel.regulator not in drivers or len(drivers) < 2:
        raise ValueError("Need a varying regulator and alternative signal")
    gates = {None: np.array([1.0])}
    for key, x in drivers.items():
        post = x[:, 1:]
        if np.ptp(post) > 0 and post.min() >= 0:
            gates[key] = np.median(post[post > 0]) * np.geomspace(0.01, 100, size)
    fits = {}
    for arm, choices in zip(
        ARMS,
        [
            {k: np.zeros(1) for k in drivers},
            {panel.regulator: tau},
            {k: tau for k in drivers if k != panel.regulator},
        ],
        strict=True,
    ):
        law = _pick(panel, choices, gates)
        subset = gates
        for _ in range(2):
            choices = {law.driver: _refine(choices[law.driver], law.tau)}
            subset = {law.gate: _refine(subset[law.gate], law.half)}
            candidate = _pick(panel, choices, subset)
            if candidate.train_mse <= law.train_mse:
                law = candidate
        fits[arm] = law
    return fits


def reconstruct(panel: Panel, law: Law) -> np.ndarray:
    """Conditional post-start values. No response values are used."""
    f = _waves(panel, law.driver, np.array([law.tau]), law.initial or 0.0)
    q = _gate(panel, law.gate, np.array([law.half]))
    return (q * (law.offset + law.gain * f)).reshape(len(panel.response), -1)


def fold(panel: Panel, omitted: int, *, size: int = 33) -> dict:
    """Select on other events and retain the conditional evidence for one event."""
    n = len(panel.response)
    if not 0 <= omitted < n:
        raise ValueError("Invalid event")
    fits = fit(panel.rows(np.arange(n) != omitted), size=size)
    unseen = panel.rows(np.array([omitted]))
    actual = unseen.response[0, 1:]
    results = {}
    for arm, law in fits.items():
        values = reconstruct(unseen, law)[0]
        results[arm] = {
            "law": asdict(law),
            "mse": float(np.mean((values - actual) ** 2)),
            "predicted": values.tolist(),
        }
    return results
