"""Find admissible production revisions from a typed graph and training forecasts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict

import numpy as np

from autoformalism.research.equilibrium_revision import (
    calibrate,
    enumerate_revisions,
    ordered_excursion,
)


def _series(row: dict, field: str, name: str) -> np.ndarray:
    """Read a complete aligned channel used as training evidence."""
    values = np.asarray(row[field][name], dtype=float)
    if values.shape != np.shape(row["time"]) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {field} series {name} in {row['trajectory_id']}")
    return values


def _validate_events(events: Sequence[dict]) -> None:
    ids = [row["trajectory_id"] for row in events]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not all(isinstance(key, str) and key.startswith("train_") for key in ids)
    ):
        raise ValueError("Require distinct training events")
    for row in events:
        time = np.asarray(row["time"], dtype=float)
        if (
            time.ndim != 1
            or len(time) < 2
            or not np.isfinite(time).all()
            or np.any(np.diff(time) <= 0)
            or type(row["rest"]) is not bool
        ):
            raise ValueError("Invalid time grid or reference-regime flag")
        if "quiet_until" in row and not np.isfinite(row["quiet_until"]):
            raise ValueError("Invalid end of pre-intervention interval")


def _scan(
    name: str, spec: dict, events: Sequence[dict], tol: float | None, relative: float
) -> dict:
    evidence = {"needs_rest": [], "needs_dip": [], "needs_rise": []}
    result = {
        "eligible": False,
        "reason": "",
        "calibration": None,
        "revisions": [],
        "evidence": evidence,
    }

    def abstain(reason: str) -> dict:
        return result | {"reason": reason}

    if spec["kind"] != "relaxation" or spec["nonnegative"] is not True:
        return abstain("Requires a declared nonnegative first-order relaxation")
    if any(
        name not in row["observed"] or name not in row["predicted"] for row in events
    ):
        return abstain("Target requires training observations and parent predictions")
    active = spec["active"]
    if active not in ("zero", "fixed", "modulated", "other"):
        raise ValueError(f"Unknown production family {active}")
    fixed = spec.get("fixed_level")
    if fixed is not None and (not np.isfinite(fixed) or fixed < 0):
        raise ValueError("Invalid fixed production floor")
    sources = set(spec["sources"])
    pulse_sources = set(spec.get("pulse_sources", sources))
    if not pulse_sources <= sources:
        raise ValueError("An initial pulse source must be graph-admissible")
    times = [np.asarray(r["time"], dtype=float) for r in events]
    obs = [_series(r, "observed", name) for r in events]
    predictions = [_series(r, "predicted", name) for r in events]
    series = {
        source: [_series(r, "observed", source) for r in events]
        for source in sorted(sources)
        if all(source in r["observed"] for r in events)
    }
    rest = [r["rest"] for r in events]
    cal = calibrate(times, obs, series, rest)
    if cal is None:
        return abstain("Insufficient stable reference data or target variation")
    tol = relative * cal.target_scale if tol is None else tol
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("The target tolerance must be positive and finite")
    result.update(eligible=True, tolerance=float(tol), calibration=asdict(cal))
    for row, t, y, pred in zip(events, times, obs, predictions, strict=True):
        key = row["trajectory_id"]
        tail = t >= t[0] + 0.8 * (t[-1] - t[0])
        if (
            active == "zero"
            and row["rest"]
            and cal.level > tol
            and np.max(np.abs(y[tail] - cal.level)) <= tol
            and cal.level - float(np.mean(pred[tail])) > tol
        ):
            evidence["needs_rest"].append(key)
        if (
            active == "fixed"
            and fixed is not None
            and min(fixed, pred[0]) - min(y[1:]) > tol
        ):
            evidence["needs_dip"].append(key)
        # A transient initialized at t0 can be nominated by an untreated
        # response or by the prefix preceding the first externally forced change.
        end = row.get("quiet_until", t[-1] if row["rest"] else t[0])
        quiet = t <= end
        if quiet.sum() >= 3 and abs(pred[0] - y[0]) <= tol:
            witness = ordered_excursion(t[quiet], y[quiet], pred[quiet], cal.level, tol)
            if witness["observed_sequence"] and witness["missing_rise"]:
                evidence["needs_rise"].append(key)
    # An extra initial state must have a source that varies at time zero.
    variable_initial = {
        source
        for source in pulse_sources & cal.source_scales.keys()
        if np.ptp([v[0] for v in series[source]]) > 1e-12 * cal.source_scales[source]
    }
    kwargs = {"nonnegative": True, "relaxation": True}
    steady = enumerate_revisions(
        sorted(cal.source_scales),
        **kwargs,
        needs_rest=bool(evidence["needs_rest"]),
        needs_dip=bool(evidence["needs_dip"]),
    )
    transient = enumerate_revisions(
        sorted(variable_initial),
        **kwargs,
        needs_rise=bool(evidence["needs_rise"]),
    )
    result["revisions"] = [asdict(r) for r in dict.fromkeys((*steady, *transient))]
    result["reason"] = "Training witnesses screened"
    return result


def nominate_equations(
    graph: Mapping[str, dict],
    events: Sequence[dict],
    *,
    tolerances: Mapping[str, float] | None = None,
    relative_tolerance: float = 0.05,
) -> dict:
    """Scan every declared equation, keeping evidence and abstentions per target.

    Inputs are fit-panel events. A graph's sources have already been approved
    for use at forecast time. Target-specific absolute tolerances take priority
    over the default fraction of its training scale.
    """
    _validate_events(events)
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0:
        raise ValueError("Invalid relative tolerance")
    tolerances = {} if tolerances is None else tolerances
    if not tolerances.keys() <= graph.keys():
        raise ValueError("Tolerance refers to an undeclared target")
    return {
        name: _scan(name, spec, events, tolerances.get(name), relative_tolerance)
        for name, spec in sorted(graph.items())
    }
