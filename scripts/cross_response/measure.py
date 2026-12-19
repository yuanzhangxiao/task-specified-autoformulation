"""Response checks shared by every target, intervention and equation family."""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoformalism.research import (
    discovery_checks,
    fit_contrasts,
    fit_feedback,
    fit_protection,
    fitting_features,
    response_shape,
)
from autoformalism.research.input_contrast_revision import POLICY

from . import runtime

TOL = 2e-8


def shape(time, actual, forecast) -> dict:
    """Inspect the fitted peak itself as well as the value at the observed peak.

    Return the first maximum absolute change. Require its fitted counterpart to
    lie on the same contiguous high response, even with tied or unequal knots.
    All times are sample times. Only measured changes define the time window.
    """
    t, y, f = (np.asarray(x, dtype=float) for x in (time, actual, forecast))
    if (
        t.ndim != 1
        or not len(t)
        or t.shape != y.shape
        or y.shape != f.shape
        or not np.all(np.diff(t) > 0)
        or not np.isfinite([t, y, f]).all()
    ):
        raise ValueError("Expected aligned, finite changes on increasing times")
    i, j = int(np.argmax(abs(y))), int(np.argmax(abs(f)))
    if not y[i]:
        raise ValueError("The observations have no response")
    y0 = float(y[i])
    limit = POLICY["max_relative_peak_error"]
    oriented = y / y0
    high = oriented >= (1 - limit)
    left = np.flatnonzero(~high[:i])
    right = np.flatnonzero(~high[i:])
    a = int(left[-1] + 1) if len(left) else 0
    b = int(i + right[0] - 1) if len(right) else len(high) - 1

    def recovery(z):
        half, reverse = response_shape._recovery(z)
        return [None if k is None else float(t[k]) for k in (half, reverse)]

    amplitude_error = float(abs(f[j] / y0 - 1))
    half, cross = recovery(oriented)
    fh, fc = recovery(f / y0)
    return {
        "window": [float(t[a]), float(t[b])],
        "actual_peak": y0,
        "actual_time": float(t[i]),
        "at_observed_time": float(f[i]),
        "peak_error": float(abs(f[i] / y0 - 1)),
        "fitted_peak": float(f[j]),
        "fitted_time": float(t[j]),
        "amplitude_error": amplitude_error,
        "timing_error": float(abs(t[j] - t[i])),
        "timing_ok": bool(a <= j <= b and f[j] / y0 > 0),
        "magnitude_ok": amplitude_error <= limit,
        "actual_half": half,
        "fitted_half": fh,
        "actual_reversal": cross,
        "fitted_reversal": fc,
    }


def changes(pair: dict, curves: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the input orientation fixed across outputs. Both runs may be active."""
    u, v = curves[pair["on"]], curves[pair["off"]]
    k, start = pair["target"], pair["start"]
    if not np.array_equal(u["time"], v["time"]) or not 0 < start < len(u["time"]):
        raise ValueError("Inconsistent observations or start")
    t = np.asarray(u["time"], float)[start:]
    y, f = (
        np.subtract(u[field][k], v[field][k])[start:]
        for field in ("observed", "predicted")
    )
    return t, y, f


def annotate(pair: dict, curves: dict, sd: float) -> dict:
    """Additional qualification on top of the existing contrast criteria."""
    if not pair["informative"]:
        return dict(pair, resolved=False, signal_visible=False, shape=None)
    pair = runtime.direction(pair, curves, sd)
    t, y, f = changes(pair, curves)
    measured = shape(t, y, f)
    if (
        measured["actual_peak"] != pair["observed"]
        or measured["at_observed_time"] != pair["predicted"]
    ):
        raise ValueError("Peak or intervention mismatch")
    # Engineering threshold screens isolated spikes. It supplies no noise law.
    floor = fitting_features._floor(t, y, sd)
    top = int(np.argmax(abs(y)))
    nearby = any(0 <= j < len(y) and y[j] / y[top] >= 0.5 for j in (top - 1, top + 1))
    return {
        **pair,
        "signal_visible": bool(abs(y[top]) > floor and nearby),
        "relative_rmse": pair["rmse"] / pair["rms"],
        "shape": measured,
        "resolved": pair["adequate"]
        and measured["timing_ok"]
        and measured["magnitude_ok"],
    }


def describe(contract: dict, rows: list[dict], replay: dict, scales: dict) -> dict:
    """Build a report from training rollouts only, preserving old fit limits."""
    curves = replay["curves"]
    ledger = {c["trajectory_id"]: c for c in curves}
    checks = fit_contrasts.assess(contract, rows, curves, scales)
    checks["pairs"] = [
        annotate(x, ledger, scales[x["target"]]) for x in checks["pairs"]
    ]
    points, landmarks = fit_feedback.landmarks(curves, scales)
    mean, per = discovery_checks.error(curves, scales)
    return {
        "nmse": mean,
        "per_target": per,
        "events": {
            k: discovery_checks.error([row], scales)[1] for k, row in ledger.items()
        },
        "points": points,
        "landmarks": landmarks,
        "contrasts": checks,
        "scales": scales,
        "reasons": list(replay.get("reasons", [])),
    }


def key(p: dict) -> tuple[str, str, str, str]:
    return tuple(p[k] for k in ("driver", "on", "off", "target"))


def related(report: dict, witness: dict) -> list[dict]:
    """All already adequate responses to exactly this input change."""
    return [
        x
        for x in report["contrasts"]["pairs"]
        if x["adequate"] and key(x)[:3] == key(witness)[:3]
    ]


def priorities(report: dict) -> list[dict]:
    """Rank unambiguous reversals without naming a channel or measurement."""

    def rank(p):
        return (
            -bool(related(report, p)),
            -p["relative_rmse"],
            -p["rms"] / report["scales"][p["target"]],
            key(p),
        )

    return sorted(
        [
            p
            for p in report["contrasts"]["pairs"]
            if p["signal_visible"] and not p["sign_ok"] and not p["changed_auxiliaries"]
        ],
        key=rank,
    )


def counts(report: dict) -> dict:
    pairs = report["contrasts"]["pairs"]
    return {
        "pairs": len(pairs),
        "directions": dict(Counter(x["direction"] for x in pairs)),
        "adequate": sum(x["adequate"] for x in pairs),
        "resolved": sum(x["resolved"] for x in pairs),
        "clean_reversals": len(priorities(report)),
    }


def lookup(report: dict, pair: dict) -> dict:
    (entry,) = [x for x in report["contrasts"]["pairs"] if key(x) == key(pair)]
    return entry


def preserved(before: dict, after: dict, witness: dict) -> list[str]:
    """Preserve absolute levels and previously successful companion responses."""
    lost = fit_protection.violations(before, after)
    for p in related(before, witness):
        q = lookup(after, p)
        if not q["adequate"] or q["relative_rmse"] > p["relative_rmse"] + TOL:
            lost.append("response_rmse/" + p["target"])
        for metric in ("peak_error", "amplitude_error", "timing_error"):
            limit = p["shape"][metric]
            if q["shape"][metric] > limit + TOL * max(1, limit):
                lost.append(metric + "/" + p["target"])
        if p["resolved"] and not q["resolved"]:
            lost.append("peak_shape/" + p["target"])
    return sorted(set(lost))


def fixed_control_bound(pair: dict, report: dict, curves: dict) -> dict:
    """Lower bound when the off event and on prefix cannot change.

    Post-change on residual equals the fixed off residual plus the difference
    residual. Reverse triangle inequality gives its minimum length in a ball.
    The pointwise peak restriction is dropped, so the bound is conservative.
    """
    n = pair["target"]
    start = pair["start"]
    on, off = pair["on"], pair["off"]
    _, truth, _ = changes(pair, curves)

    def err(k):
        return np.subtract(curves[k]["predicted"][n], curves[k]["observed"][n])

    allowed = POLICY["max_relative_rmse"] * np.linalg.norm(truth)
    level = max(0, float(np.linalg.norm(err(off)[start:]) - allowed))
    prefix = err(on)[1:start]
    bound = (float(prefix @ prefix) + level**2) / (
        (len(err(on)) - 1) * report["scales"][n] ** 2
    )
    cap = fit_protection.limits(report)["events"][on][n] + fit_protection.ROUND_OFF
    return {
        "nmse_floor": bound,
        "nmse_cap": cap,
        "must_change_control_or_prefix": bool(bound > cap + TOL * max(1, bound, cap)),
        "assumption": "Fixed reference forecast and unchanged exposed prefix",
    }
