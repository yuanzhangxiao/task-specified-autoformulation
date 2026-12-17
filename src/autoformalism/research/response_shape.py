"""Observation-anchored shape residuals on matched training events.

Each mandatory informative contrast has equal weight. Within a contrast, the
rise, peak, initial recovery, reversal sample and tail split that weight equally
among the phases present. Only the observed curve chooses the phase boundaries.
Off-event and per-target safeguards remain the responsibility of ProtectedSearch.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from autoformalism.research import fit_contrasts
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.staged_fit_search import Search
from autoformalism.research.training_route_refit import windows


def _pairs(report: dict) -> list[dict]:
    return [
        p for p in report["contrasts"]["pairs"] if p["mandatory"] and p["informative"]
    ]


def _first(mask: np.ndarray, start: int) -> int | None:
    indices = np.flatnonzero(mask[start:])
    return start + int(indices[0]) if len(indices) else None


def _recovery(oriented: np.ndarray) -> tuple[int | None, int | None]:
    """Find half-height and a subsequent opposite sign after the oriented peak."""
    peak = int(np.argmax(oriented))
    if oriented[peak] <= 0:
        return None, None
    return (
        _first(oriented <= 0.5 * oriented[peak], peak + 1),
        _first(oriented < 0, peak + 1),
    )


def _phases(signal: np.ndarray) -> dict[str, slice]:
    """Use the first opposite-sign sample, or half-height for one-sided decay."""
    peak = int(np.argmax(np.abs(signal)))
    height = signal[peak]
    if height == 0 or not np.isfinite(signal).all():
        raise ValueError("Expected a finite, nonzero contrast")
    half, crossing = _recovery(signal / height)
    stop = len(signal) if half is None else half + 1
    if crossing is not None:
        stop = crossing
    after = stop + int(crossing is not None)
    phases = {
        "rise": slice(0, peak),
        "peak": slice(peak, peak + 1),
        "recovery": slice(peak + 1, stop),
        "reversal": slice(stop, after),
        "tail": slice(after, len(signal)),
    }
    return {k: v for k, v in phases.items() if v.start < v.stop}


def _weights(signal: np.ndarray) -> np.ndarray:
    phases = _phases(signal)
    w = np.empty(len(signal))
    for phase in phases.values():
        w[phase] = 1 / np.sqrt(len(phases) * len(w[phase]))
    return w / np.max(np.abs(signal))


def operator(
    engine: Search, reference: dict
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Map normalized residuals and tangents to phase-balanced residuals."""
    pairs = _pairs(reference)
    if not pairs:
        return None
    if reference["contrasts"]["scope"] != fit_contrasts.scope(
        engine.contract, engine.train, engine.scales
    ) or any(not row.trajectory_id.startswith("train_") for row in engine.rows):
        raise ValueError("Expected matching training contrasts")
    blocks = []
    for p in pairs:
        (window,) = windows(engine, {"target": p["target"], "pairs": [p]})
        j, on, off = window[:3]
        signal = engine.obs[j, on] - engine.obs[j, off]
        blocks.append((j, on, off, _weights(signal) * engine.scale[j]))
    factor = np.sqrt(sum(len(w) for _, _, _, w in blocks) / len(blocks))

    def transform(errors: np.ndarray) -> np.ndarray:
        if errors.ndim != 3 or errors.shape[:2] != engine.obs.shape:
            raise ValueError("Expected target, sample and residual/tangent axes")
        return factor * np.concatenate(
            [(errors[j, on] - errors[j, off]) * w[:, None] for j, on, off, w in blocks]
        )

    return transform


def _describe(pair: dict, curves: dict, events: dict) -> dict:
    on, off = curves[pair["on"]], curves[pair["off"]]
    target, start = pair["target"], pair["start"]
    t = np.asarray(on["time"])
    if (
        not np.array_equal(t, off["time"])
        or not 0 < start < len(t)
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Invalid comparison window")
    t = t[start:]
    signal, estimate = [
        np.subtract(on[k][target], off[k][target])[start:]
        for k in ("observed", "predicted")
    ]
    if not all(x.shape == t.shape and np.isfinite(x).all() for x in (signal, estimate)):
        raise ValueError("Invalid response curve")
    phases = _phases(signal)
    peak = phases["peak"].start
    if (
        t[peak] != pair["peak_time"]
        or signal[peak] != pair["observed"]
        or estimate[peak] != pair["predicted"]
        or not np.isclose(np.mean((estimate - signal) ** 2) ** 0.5, pair["rmse"])
    ):
        raise ValueError("Stale response comparison")
    # Signed fractions orient positive and negative responses consistently.
    truth = signal / signal[peak]
    fitted = estimate / signal[peak]
    errors = fitted - truth
    threshold = POLICY["max_relative_peak_error"]
    flags = []
    if peak and np.mean(errors[:peak]) < -threshold:
        flags.append("weak_rise")
    if abs(errors[peak]) > threshold:
        flags.append("weak_peak" if errors[peak] < 0 else "excess_peak")
    half, crossing = _recovery(truth)
    fitted_half, fitted_crossing = _recovery(fitted)
    # Require a material miss both in absolute response and in shape relative
    # to the fitted peak. A uniformly larger gain alone is not slower decay.
    amplitude = float(max(fitted))
    if half is not None and amplitude > threshold:
        region = slice(half, (crossing if crossing is not None else half) + 1)
        if np.any(
            (errors[region] > threshold)
            & (fitted[region] / amplitude - truth[region] > threshold)
        ):
            flags.append("slow_recovery")
        if (
            crossing is not None
            and fitted[crossing] > threshold
            and (fitted_crossing is None or fitted_crossing > crossing)
        ):
            flags.append("late_reversal")
    others = [e[target] for key, e in events.items() if key != pair["on"]]
    return {
        **pair,
        "flags": flags,
        "rise_and_slow_recovery": "weak_rise" in flags and "slow_recovery" in flags,
        "observed_half_time": float(t[half]) if half is not None else None,
        "predicted_half_time": float(t[fitted_half])
        if fitted_half is not None
        else None,
        "observed_reversal_time": float(t[crossing]) if crossing is not None else None,
        "predicted_reversal_time": float(t[fitted_crossing])
        if fitted_crossing is not None
        else None,
        "phase_errors": {
            name: {
                "signed_mean": float(np.mean(errors[s])),
                "rmse": float(np.mean(errors[s] ** 2) ** 0.5),
            }
            for name, s in phases.items()
        },
        "loss": float(np.sum(((estimate - signal) * _weights(signal)) ** 2)),
        "off_event_nmse": events[pair["off"]][target],
        "other_events_nmse": float(np.mean(others)),
    }


def assess(report: dict, curves: list[dict]) -> dict:
    """Describe terminal response discrepancies without changing admission gates."""
    by_id = {r["trajectory_id"]: r for r in curves}
    if (
        len(by_id) != len(curves)
        or not all(k.startswith("train_") for k in by_id)
        or by_id.keys() != report["events"].keys()
    ):
        raise ValueError("Expected one curve per training event")
    pairs = [_describe(p, by_id, report["events"]) for p in _pairs(report)]
    return {
        "status": "no_evidence"
        if not pairs
        else ("adequate" if all(p["adequate"] for p in pairs) else "mismatch"),
        "causal_attribution": False,
        "pairs": pairs,
        "loss": float(np.mean([p["loss"] for p in pairs])) if pairs else None,
    }
