"""Audit candidate curves against the original training fit on the finer grid."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

import numpy as np

from autoformalism.research.multifeature_refit import POLICY, Meal, peaks


def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def excursions(meal: Meal, prediction: np.ndarray) -> dict:
    """Describe reversals on paired intervals, without scoring or selecting on them."""
    y = meal.measured

    def window(i, j):
        if j <= i:
            return None
        return {
            "minutes": [float(meal.time[i]), float(meal.time[j])],
            "observed": float(y[j] - y[i]),
            "predicted": float(prediction[j] - prediction[i]),
        }

    # Largest measured decline before the observed maximum. Ignore onset
    # and the peak itself. No decline gives no interval.
    before = y[1 : meal.center]
    end = int(np.argmax(np.maximum.accumulate(before) - before))
    start = int(np.argmax(before[: end + 1]))
    # Largest forecast rise after both main peaks. Its interval can vary by
    # model, so always report the simultaneous measured change alongside it.
    offset = max(meal.center, int(np.argmax(prediction)))
    after = prediction[offset:]
    high = int(np.argmax(after - np.minimum.accumulate(after)))
    low = int(np.argmin(after[: high + 1]))
    return {
        "observed_pre_peak_drop": window(1 + start, 1 + end),
        "predicted_rebound": window(offset + low, offset + high),
    }


def measure(meal: Meal, prediction: np.ndarray) -> dict:
    """Measure broad phases independently of local contrasts and fitted timing."""
    if prediction.shape != meal.time.shape or not np.isfinite(prediction).all():
        raise ValueError("Misaligned meal forecast")
    error = prediction - meal.measured
    parts = meal.blocks(error)
    levels = {k: _rmse(v) for k, v in parts.items()}
    levels["curve"] = _rmse(error[1:])
    high, issue = peaks._time(meal.time, prediction)
    truth = float(meal.time[meal.center])
    # Compare signed changes on the same clock, including when the predicted
    # maximum falls outside the interval spanned by the shoulder samples.
    left, center, right = min(meal.neighbors), meal.center, max(meal.neighbors)

    def changes(y):
        return [float(y[center] - y[left]), float(y[right] - y[center])]

    return {
        "diagnostic_only": excursions(meal, prediction),
        "window_minutes": [float(meal.time[j]) for j in (left, center, right)],
        "observed_changes": changes(meal.measured),
        "predicted_changes": changes(prediction),
        "peak_issue": issue,
        "observed_min": truth,
        "observed_height": float(meal.measured[meal.center]),
        "peak_min": high,
        "peak_height": float(max(prediction)),
        "timing_error": None if high is None else high - truth,
        "height_error": float(max(prediction) - meal.measured[meal.center]),
        "rmse": levels,
        "score": mean(float(np.mean(v * v)) for v in parts.values()),
    }


def audit(meals: list[Meal], curves: list, original_nmse: float, nmse: float) -> dict:
    """Count each dose once and identify each event responsible for a veto."""
    by_id = {r["trajectory_id"]: r for r in curves}
    if (
        len(by_id) != len(curves)
        or not meals
        or not np.isfinite([original_nmse, nmse]).all()
    ):
        raise ValueError("Invalid replay")
    errors = {}
    issues = []
    scores = defaultdict(list)
    for m in meals:
        row = by_id[m.key]
        size = len(m.time)
        if (
            not np.array_equal(row["time"][-size:], m.time)
            or not np.array_equal(row["observed"]["I"][-size:], m.measured)
            or len(row["predicted"]["I"]) != len(row["time"])
        ):
            raise ValueError("Changed observation or time grid")
        old = measure(m, m.original)
        new = measure(m, np.array(row["predicted"]["I"][-size:]))
        scores[m.group].append((old["score"], new["score"]))
        veto = []
        if new["timing_error"] is None or abs(new["timing_error"]) > m.allowed:
            veto.append("timing")
        if abs(new["height_error"]) > m.height_budget() + 1e-3:
            veto.append("height")
        for phase in ("rise", "fall", "curve"):
            if (
                new["rmse"][phase] ** 2
                > POLICY["phase_mse_factor"] * old["rmse"][phase] ** 2 + 1e-7
            ):
                veto.append(phase)
        errors[m.key] = {
            "original": old,
            "new": new,
            "veto": veto,
            "allowed_minutes": m.allowed,
            "height_budget": m.height_budget(),
            "group": m.group,
        }
        issues.extend(f"{m.key}/{name}" for name in veto)
    before, after = np.mean(
        [np.mean(group, axis=0) for group in scores.values()], axis=0
    )
    if after > (1 - POLICY["min_shape_gain"]) * before or before <= 1e-12:
        issues.append("insufficient_shape_improvement")
    if nmse > original_nmse * POLICY["total_nmse_factor"] + 1e-12:
        issues.append("total_nmse")
    return {
        "events": errors,
        "issues": issues,
        "original_nmse": original_nmse,
        "nmse": nmse,
        "original_shape": float(before),
        "shape": float(after),
        "relative_gain": float(1 - after / before) if before > 1e-12 else None,
    }


def recommend(reports: dict) -> dict:
    """Demand reproducible improvements. Prefer a fixed-graph repair when available."""
    options = []
    diagnostics = {}
    for label, report in reports.items():
        verdicts = report["branches"]
        problems = set()
        if not report["paired_stop"] or set(verdicts) != {"retained", "slower"}:
            problems.add("unsettled")
        for b in verdicts.values():
            if not b["passed"] or b["regressions"] != [] or not b.get("shape"):
                problems.add("failed_replay_or_guard")
            if b.get("shape"):
                problems.update(b["shape"]["issues"])
        diagnostics[label] = sorted(problems)
        if not problems:
            options.append(
                (
                    label.startswith("edited-"),
                    max(b["shape"]["shape"] for b in verdicts.values()),
                    label,
                )
            )
    if options:
        edit, _, choice = min(options)
        return {
            "action": "review_edit" if edit else "review_refit",
            "choice": choice,
            "text": (
                "Both starts passed the timing, height, phase and trajectory "
                "checks. Review this training alternative before promotion."
            ),
            "diagnostics": diagnostics,
        }
    return {
        "action": "retain_original",
        "choice": None,
        "diagnostics": diagnostics,
        "text": (
            "No tested repair passed from both starts. Preserve the incumbent. "
            "Check peak height and both sides of the response together. "
            "Unsettled solves cannot establish an equation failure."
        ),
    }
