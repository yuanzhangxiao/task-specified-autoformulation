"""Training witnesses for the proposer, with no assumed equation family."""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoformalism.research.double_peak import pair
from autoformalism.research.fitting_features import _floor, nominate_features
from autoformalism.research.staged_fit_search import Search


def _pair(y: np.ndarray, t: np.ndarray, floor: float) -> dict | None:
    """The shared reversal finder returns sample indices, even on other clocks."""
    if len(y) < 3:
        return None
    match = pair(y, floor)
    if not match:
        return None
    idx = [int(i) for i in match["minutes"]]
    return {"indices": idx, "times": t[idx].tolist(), "depth": match["dip"]}


def landmarks(curves: list, scales: dict) -> tuple[list, list]:
    """Separate witnessed reversals from peak or dip level errors."""
    points = nominate_features(curves, scales)
    events, missed = [], []
    for c in curves:
        t = np.asarray(c["time"])
        for name, sd in scales.items():
            y = np.asarray(c["observed"][name])
            p = np.asarray(c["predicted"][name])
            i, k = int(y.argmax()), int(p.argmax())
            j = int(np.argmax(abs(p - y)))
            floor = _floor(t, y, sd)
            expected, actual = _pair(y, t, floor), _pair(p, t, floor)
            item = {
                "trajectory_id": c["trajectory_id"],
                "target": name,
                "observed_max_time": float(t[i]),
                "predicted_max_time": float(t[k]),
                "max_at_boundary": i in (0, len(t) - 1) or k in (0, len(t) - 1),
                "largest_error_time": float(t[j]),
                "signed_error_sd": float((p[j] - y[j]) / sd),
                "observed_pair": expected,
                "predicted_pair": actual,
            }
            events.append(item)
            if expected:
                a, b, d = expected["indices"]
                item["reversal_retained"] = bool(actual and p[a] > p[b] < p[d])
                if not item["reversal_retained"]:
                    missed.append((item, y, p, floor))
    counts = Counter(r["target"] for r, *_ in missed)
    used = {(r["trajectory_id"], r["target"], r["index"]) for r in points}
    for r, y, p, floor in missed:
        n = r["target"]
        if counts[n] < 2:
            continue
        m = r["observed_pair"]
        for i, t, label in zip(
            m["indices"],
            m["times"],
            ("first_peak", "trough", "second_peak"),
            strict=True,
        ):
            if (r["trajectory_id"], n, i) in used:
                continue
            points.append(
                {
                    "trajectory_id": r["trajectory_id"],
                    "target": n,
                    "index": i,
                    "time": t,
                    "observed": float(y[i]),
                    "predicted": float(p[i]),
                    "error": float(p[i] - y[i]),
                    "kind": label,
                    "support": counts[n],
                    "floor": floor,
                }
            )
    return points, events


def feedback(engine: Search, report: dict, action: str, repeated: list) -> dict:
    """Expose measured discrepancies and locations, withhold speculative edits."""
    focus = {p["target"] for p in repeated}
    contrast = report["contrasts"]["strongest_rare_mismatch"]
    if contrast:
        focus.add(contrast["target"])
    advice = {
        "retain": "Keep the equations for further evaluation.",
        "continue_fit": "Verify the fit before changing equations.",
        "check_numerics": "Check the local perturbations and sampled domains.",
        "insufficient_excitation": "Request a matched change in the required input.",
        "review_fit": "Check the remaining error before attributing it to an equation.",
        "review_constraints": "Review failed public checks and numerical feasibility.",
        "review_input": "Check the fitted input path against the matched response.",
        "review_equations": "Compare response laws at the recurring misses.",
    }
    return {
        "next_step": advice[action],
        "equation_review_requested": action == "review_equations",
        "equations": {
            n: {
                "expression": engine.formula["equations"][n],
                "sources": report["fit"]["effective_sources"][n],
            }
            for n in sorted(focus)
        },
        "rare_mismatch": contrast,
        "preserve": {
            n: max(report["events"], key=lambda k: report["events"][k][n])
            for n in engine.names
        },
        "largest_errors": sorted(
            report["landmarks"], key=lambda r: -abs(r["signed_error_sd"])
        )[:5],
        "generalization_assessed": False,
    }
