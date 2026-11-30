"""Bounded equation revisions for a declared nonnegative first-order relaxation.

The caller supplies training events and the graph's permitted causal sources.
A pulse adds a latent state with shared decay time and a causal time-zero map.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class Revision:
    """One operator and its signed source displacement from rest."""

    kind: Literal["fixed", "modulated", "pulse"]
    source: str | None = None
    direction: int = 0

    def __post_init__(self):
        if self.kind == "fixed" and self.source is None and self.direction == 0:
            return
        if (
            self.kind in ("modulated", "pulse")
            and isinstance(self.source, str)
            and self.source.strip()
            and type(self.direction) is int
            and self.direction in (-1, 1)
        ):
            return
        raise ValueError("Invalid resting-drive revision")


@dataclass(frozen=True)
class Calibration:
    """Training-only resting levels and shared population standard deviations."""

    level: float
    target_scale: float
    references: dict[str, float]
    source_scales: dict[str, float]

    def __post_init__(self):
        if not np.isfinite(self.level) or self.level < 0:
            raise ValueError("The nonnegative relaxation requires a finite rest level")
        if not np.isfinite(self.target_scale) or self.target_scale <= 0:
            raise ValueError("The target scale must be finite and positive")
        if self.references.keys() != self.source_scales.keys():
            raise ValueError("Each calibrated source needs a reference and scale")
        for name in self.references:
            if (
                not isinstance(name, str)
                or not name.strip()
                or not np.isfinite(self.references[name])
                or not np.isfinite(self.source_scales[name])
                or self.source_scales[name] <= 0
            ):
                raise ValueError("Invalid source calibration")


def _time(values: ArrayLike) -> np.ndarray:
    t = np.asarray(values, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Event needs at least two finite, increasing times")
    return t


def _series(values: ArrayLike, times: np.ndarray) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    if y.shape != times.shape or not np.isfinite(y).all():
        raise ValueError("Each series must have one finite value at each event time")
    return y


def _rest_level(
    times: Sequence[np.ndarray],
    series: Sequence[np.ndarray],
    rest: Sequence[bool],
    fraction: float,
    stability: float,
) -> tuple[float, float] | None:
    pooled = np.concatenate(series)
    scale = float(np.std(pooled))
    # The tolerance for a nearly constant series is a floating-point floor
    # expressed in its own units; changing units must not change the decision.
    roundoff = 32 * np.finfo(float).eps * float(np.max(np.abs(pooled)))
    means, minima, maxima = [], [], []
    for t, y, keep in zip(times, series, rest, strict=True):
        if keep:
            left = t[-1] - fraction * (t[-1] - t[0])
            mask = t > left
            grid = np.r_[left, t[mask]]
            tail = np.r_[np.interp(left, t, y), y[mask]]
            means.append(float(np.trapezoid(tail, grid) / (t[-1] - left)))
            minima.append(float(tail.min()))
            maxima.append(float(tail.max()))
    if max(maxima) - min(minima) > stability * scale + roundoff:
        return None
    return float(np.median(means)), scale if scale > roundoff else 0.0


def calibrate(
    times: Sequence[ArrayLike],
    target_values: Sequence[ArrayLike],
    source_values: Mapping[str, Sequence[ArrayLike]],
    rest: Sequence[bool],
    *,
    tail_fraction: float = 0.2,
    stability_fraction: float = 0.1,
) -> Calibration | None:
    """Calibrate on fitting events with explicitly identified rest controls.

    All selected rest tails must remain within one empirical stability band.
    A drifting rest source or a source constant across the entire training
    set is excluded. The caller must only supply training observations.
    """
    if (
        not 0 < tail_fraction <= 1
        or not np.isfinite(stability_fraction)
        or stability_fraction < 0
    ):
        raise ValueError("Invalid tail fraction or stability tolerance")
    if len(times) != len(target_values) or len(times) != len(rest):
        raise ValueError("Time, target and rest lists must index the same events")
    if any(not isinstance(flag, (bool, np.bool_)) for flag in rest):
        raise ValueError("Each fitting event needs a Boolean rest indicator")
    grids = [_time(t) for t in times]
    targets = [_series(y, t) for y, t in zip(target_values, grids, strict=True)]
    if not any(rest) or any(np.any(y < 0) for y in targets):
        return None
    target = _rest_level(grids, targets, rest, tail_fraction, stability_fraction)
    if target is None:
        return None
    level, scale = target
    if scale == 0:
        # A constant positive target still identifies a rest level and units.
        scale = abs(level)
    if scale == 0:
        return None
    references, scales = {}, {}
    for name, events in source_values.items():
        series = [_series(y, t) for y, t in zip(events, grids, strict=True)]
        source = _rest_level(grids, series, rest, tail_fraction, stability_fraction)
        if source is not None and source[1] > 0:
            references[name], scales[name] = source
    return Calibration(level, scale, references, scales)


def enumerate_revisions(
    sources: Iterable[str],
    *,
    nonnegative: bool,
    relaxation: bool,
    needs_rest: bool = False,
    needs_dip: bool = False,
    needs_rise: bool = False,
) -> tuple[Revision, ...]:
    """Enumerate only compatible operators over the caller's declared sources.

    For a parent requiring an onset pulse, keep its existing production law
    and add the pulse after computing that law. The source must be available
    at time zero. A modulated drive needs the source during the rollout.
    """
    if not nonnegative or not relaxation:
        return ()
    unique = set(sources)
    if any(not isinstance(name, str) or not name.strip() for name in unique):
        raise ValueError("Expected declared source names")
    revisions = [Revision("fixed")] if needs_rest else []
    for kind, needed in (("modulated", needs_dip), ("pulse", needs_rise)):
        if needed:
            revisions.extend(
                Revision(kind, name, direction)
                for name in sorted(unique)
                for direction in (-1, 1)
            )
    return tuple(revisions)


def _activation(
    revision: Revision, source: ArrayLike, calibration: Calibration
) -> np.ndarray:
    name = revision.source
    if name not in calibration.references:
        raise ValueError(f"Missing fitting-event calibration for {name!r}")
    values = np.asarray(source, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The source must be finite")
    z = (values - calibration.references[name]) / calibration.source_scales[name]
    return np.maximum(revision.direction * z, 0.0)


def _gain(gain: float) -> None:
    if not np.isfinite(gain) or gain < 0:
        raise ValueError("Gain must be finite and nonnegative")


def resting_drive(
    revision: Revision, values: ArrayLike, calibration: Calibration, gain: float
) -> np.ndarray:
    """Evaluate a nonnegative resting drive from current modeled/source values."""
    _gain(gain)
    if revision.kind == "fixed":
        return np.full(np.shape(values), calibration.level)
    if revision.kind != "modulated":
        raise ValueError("Expected a fixed or modulated basal drive")
    amplitude = _activation(revision, values, calibration)
    return calibration.level * np.exp(-gain * amplitude)


def pulse_drive(
    revision: Revision,
    time: ArrayLike,
    initial: ArrayLike,
    calibration: Calibration,
    gain: float,
    tau: float,
) -> np.ndarray:
    """Excitation from an initial source displacement; final axis is event time."""
    _gain(gain)
    if revision.kind != "pulse" or not np.isfinite(tau) or tau <= 0:
        raise ValueError("Expected a pulse and a finite positive decay time")
    t = _time(time)
    amplitude = (
        gain * calibration.target_scale * _activation(revision, initial, calibration)
    )
    return amplitude[..., None] * np.exp(-(t - t[0]) / tau)


def _sequence(
    values: np.ndarray, start: float, level: float, tolerance: float
) -> tuple[int | None, int | None]:
    # With a qualifying rise strictly earlier, take the deepest subsequent
    # trough. A lower minimum before the rise does not erase that evidence.
    rises = values > start + tolerance
    earlier_rise = np.r_[False, np.maximum.accumulate(rises)[:-1]]
    candidates = np.flatnonzero(earlier_rise & (values < min(start, level) - tolerance))
    if not candidates.size:
        return None, None
    trough = int(candidates[np.argmin(values[candidates])])
    return int(np.argmax(values[:trough])), trough


def ordered_excursion(
    time: ArrayLike,
    observed: ArrayLike,
    predicted: ArrayLike,
    level: float,
    tolerance: float,
) -> dict:
    """Compare a rise followed by an undershoot at sampled training times.

    All excursions use the observed initial value as the common reference.
    The returned floor gap bounds a model's error *only* when its production
    is known to be bounded below by the supplied level and it starts there
    or at the observed initial value.
    """
    if not np.isfinite([level, tolerance]).all() or tolerance < 0:
        raise ValueError("Require a finite rest level and nonnegative tolerance")
    t = _time(time)
    y = _series(observed, t)
    p = _series(predicted, t)
    initial = y[0]
    peak, dip = _sequence(y, initial, level, tolerance)
    model_peak, model_dip = _sequence(p, initial, level, tolerance)
    missing_rise = peak is not None and np.max(p[: peak + 1]) <= initial + tolerance
    before = (
        (None, None)
        if dip is None
        else _sequence(p[: dip + 1], initial, level, tolerance)
    )
    return {
        "observed_sequence": peak is not None,
        "predicted_sequence": model_peak is not None,
        "missing_rise": bool(missing_rise),
        "missing_sequence": dip is not None and before[0] is None,
        "observed_peak_index": peak,
        "observed_dip_index": dip,
        "predicted_peak_index": model_peak,
        "predicted_dip_index": model_dip,
        "floor_gap": float(max(0, min(initial, level) - np.min(y))),
        "peak_error": None if peak is None else float(p[peak] - y[peak]),
        "dip_error": None if dip is None else float(p[dip] - y[dip]),
    }
