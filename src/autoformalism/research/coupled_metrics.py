"""Frozen training metrics for shared level repair under response protection.

The matched control belongs to both panels. The exposed event contributes to
the response checks only. Positive residuals and lags mean high and late.
"""

from __future__ import annotations

from math import isfinite, sqrt
from numbers import Real

import numpy as np

from autoformalism.research import discovery_checks, paired_levels
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.fit_contrasts import _checked_replay
from autoformalism.research.fitting_features import _floor
from autoformalism.research.fitting_input_support import _coverage
from autoformalism.research.trajectory_function_fitting import _rows


def _extreme(
    t: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    sign: int,
    floor: float,
    difference: bool,
) -> dict:
    """Report the global sampled extreme even when its timing is unresolved."""
    result = {}
    for name, values in (("observed", y), ("predicted", p)):
        i = int(np.argmax(sign * values))
        excursion = sign * (values[i] - (0.0 if difference else values[0]))
        status = (
            "weak"
            if excursion <= floor
            else "tied"
            if np.count_nonzero(values == values[i]) != 1
            else "boundary"
            if i in (0, len(t) - 1)
            else "resolved"
        )
        result[name] = float(values[i])
        result[name + "_status"] = status
        result[name + "_time"] = float(t[i]) if status == "resolved" else None
    a, b = result["observed_time"], result["predicted_time"]
    result["lag"] = None if a is None or b is None else b - a
    return result


def _series(
    t: np.ndarray, y: np.ndarray, p: np.ndarray, scale: float, *, difference=False
) -> dict:
    """Examine the final fifth of elapsed time and the final reading separately."""
    error = p - y
    late = error[t >= t[-1] - (t[-1] - t[0]) / 5]
    post = error if difference else error[1:]
    floor = _floor(t, y, scale)
    return {
        "rmse": float(np.sqrt(np.mean(post**2))),
        "late_rmse": float(np.sqrt(np.mean(late**2))),
        "late_bias": float(np.mean(late)),
        "final_observed": float(y[-1]),
        "final_predicted": float(p[-1]),
        "final_error": float(error[-1]),
        "peak": _extreme(t, y, p, 1, floor, difference),
        "dip": _extreme(t, y, p, -1, floor, difference),
    }


def _timing(events: dict, kind: str) -> dict:
    """Count missing and extra resolved extrema alongside matched lags."""
    cases = [item[kind] for item in events.values()]
    lags = [r["lag"] for r in cases if r["lag"] is not None]
    observed = sum(r["observed_time"] is not None for r in cases)
    predicted = sum(r["predicted_time"] is not None for r in cases)
    return {
        "observed": observed,
        "matched": len(lags),
        "missing": observed - len(lags),
        "spurious": predicted - len(lags),
        "early": sum(t < 0 for t in lags),
        "late": sum(t > 0 for t in lags),
        "on_time": sum(t == 0 for t in lags),
        "mae": float(np.mean(np.abs(lags))) if lags else None,
        "mean_lag": float(np.mean(lags)) if lags else None,
    }


def _summary(events: dict, scale: float, nmse: float) -> dict:
    """Weight events equally even if their sampling grids differ."""
    return {
        "events": events,
        "nmse": nmse,
        "rmse": scale * sqrt(nmse),
        "late_rmse": sqrt(np.mean([r["late_rmse"] ** 2 for r in events.values()])),
        "late_bias": float(np.mean([r["late_bias"] for r in events.values()])),
        "final_rmse": sqrt(np.mean([r["final_error"] ** 2 for r in events.values()])),
        "final_bias": float(np.mean([r["final_error"] for r in events.values()])),
        "peak": _timing(events, "peak"),
        "dip": _timing(events, "dip"),
    }


def _verify(train: list[dict], curves: list[dict], scales: dict, pair: dict) -> dict:
    """Check exposure, matched histories, onset, channels and training observations."""
    rows = _rows(train, "train")
    driver = pair.get("driver")
    if (
        not scales
        or scales.keys() != rows[0].targets.keys()
        or any(
            not isinstance(v, Real) or isinstance(v, bool) or not isfinite(v) or v <= 0
            for v in scales.values()
        )
        or driver not in rows[0].inputs
        or pair.get("target") not in scales
        or "peak_time" not in pair
        or type(pair.get("start")) is not int
    ):
        raise ValueError("Expected a training pair and positive target scales")
    support = _coverage({r.trajectory_id: r.inputs[driver] for r in rows})
    if support["rare_ids"] != [pair.get("on")] or not any(
        all(pair.get(k) == p[k] for k in ("on", "off", "start"))
        and pair.get("changed_auxiliaries", p["changed_auxiliaries"])
        == p["changed_auxiliaries"]
        for p in schedule_pairs(train, driver)
    ):
        raise ValueError("Expected one exposed event and a matching control")
    return {r["trajectory_id"]: r for r in _checked_replay(rows, curves, scales)}


def assess(train: list[dict], curves: list[dict], scales: dict, pair: dict) -> dict:
    """Score an already fitted replay using only its own training complement.

    Level NMSE excludes the initial sample and averages over targets and
    unexposed events. Timing requires unique, interior excursions larger
    than the observed roughness floor. Compare responses from onset onward.
    """
    events = _verify(train, curves, scales, pair)
    paired = paired_levels.assess(curves, pair)
    if (
        "observed" in pair
        and pair["observed"] != paired[pair["target"]]["observed_at_focal_peak"]
    ):
        raise ValueError("Changed observed focal response")
    ids = sorted(events.keys() - {pair["on"]})
    scales = {k: float(scales[k]) for k in sorted(scales)}
    nmse, channels = discovery_checks.error([events[k] for k in ids], scales)
    levels = {
        key: {
            name: _series(
                np.asarray(r["time"]),
                np.asarray(r["observed"][name]),
                r["predicted"][name],
                sd,
            )
            for name, sd in scales.items()
        }
        for key, r in events.items()
    }
    on, off = events[pair["on"]], events[pair["off"]]
    start = pair["start"]
    t = np.asarray(on["time"])[start:]
    return {
        "training_only": True,
        "unexposed_ids": ids,
        "unexposed_nmse": nmse,
        "unexposed": {
            name: _summary({k: levels[k][name] for k in ids}, sd, channels[name])
            for name, sd in scales.items()
        },
        "paired": paired,
        "pair_levels": {side: levels[pair[side]] for side in ("on", "off")},
        "change": {
            name: _series(
                t,
                np.subtract(on["observed"][name], off["observed"][name])[start:],
                np.subtract(on["predicted"][name], off["predicted"][name])[start:],
                sd,
                difference=True,
            )
            for name, sd in scales.items()
        },
    }
