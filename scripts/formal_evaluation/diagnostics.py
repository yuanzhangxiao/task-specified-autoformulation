"""Post-issuance features and intervention comparisons on an arbitrary event set."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from autoformalism.research import fit_contrasts, fit_feedback
from autoformalism.research import input_contrast_revision as contrasts
from autoformalism.research.fitting_features import _floor
from autoformalism.research.fitting_input_support import _coverage
from scripts.protected_rehearsal import shapes


def _pairs(rows: list[dict], driver: str) -> list[dict]:
    """Match the training design rule without sending labels to a training API."""

    def order(row):
        v = row["inputs"][driver]
        return max(abs(x - v[0]) for x in v), row["trajectory_id"]

    out = []
    for a, b in combinations(sorted(rows, key=order), 2):
        if a["time"] != b["time"] or a["covariates"] != b["covariates"]:
            continue
        if any(a["inputs"][k] != b["inputs"][k] for k in a["inputs"] if k != driver):
            continue
        if any(
            a[role][k][0] != b[role][k][0]
            for role in ("inputs", "auxiliaries", "targets")
            for k in a[role]
        ):
            continue
        diff = np.flatnonzero(np.subtract(b["inputs"][driver], a["inputs"][driver]))
        if len(diff):
            out.append(
                {
                    "off": a["trajectory_id"],
                    "on": b["trajectory_id"],
                    "start": int(diff[0]),
                    "changed_auxiliaries": sorted(
                        k
                        for k, v in a["auxiliaries"].items()
                        if v != b["auxiliaries"][k]
                    ),
                }
            )
    return out


def _contrasts(rows: list, views: list, scales: dict, targets: list[str]) -> dict:
    """Assess all external drivers. A varied auxiliary precludes attribution."""
    pairs, sources = [], {}
    for driver in rows[0]["inputs"]:
        coverage = _coverage({r["trajectory_id"]: r["inputs"][driver] for r in rows})
        values = contrasts.contrasts(_pairs(rows, driver), views, scales)
        # Use declared target order for an exact tie in observed response strength.
        focus = max(targets, key=lambda y: values[y]["signal_sd"]) if values else None
        sources[driver] = {**coverage, "comparison_target": focus}
        for key, value in values.items():
            rare = coverage["status"] == "single_event" and key == focus
            for pair in value["pairs"]:
                pairs.append(
                    fit_contrasts._record(driver, key, pair, scales[key], rare)
                )
    return {"pairs": pairs, "inputs": sources, "causal_attribution": False}


def _peaks(view: dict, name: str, scale: float) -> dict:
    """Record the original order test separately from predicting a second peak."""
    t = np.asarray(view["time"], dtype=float)
    obs = np.asarray(view["observed"][name], dtype=float)
    pred = np.asarray(view["predicted"][name], dtype=float)
    floor = _floor(t, obs, scale)
    measured = fit_feedback._pair(obs, t, floor)
    simulated = fit_feedback._pair(pred, t, floor)
    retained = False
    if measured and simulated:
        a, b, c = measured["indices"]
        retained = bool(pred[a] > pred[b] < pred[c])
    return {
        "trajectory_id": view["trajectory_id"],
        "target": name,
        "observed_pair": measured,
        "predicted_pair": simulated,
        "reversal_retained": retained,
    }


def measure(rows: list[dict], curves: list[dict], scales: dict, targets: list) -> dict:
    """Read only complete fixed pairs of target arrays and issued predictions."""
    views, tests, landmarks = [], [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, (row, curve) in enumerate(zip(rows, curves, strict=True)):
            view = {
                "trajectory_id": row["trajectory_id"],
                "time": row["time"],
                "observed": row["targets"],
                "predicted": curve,
            }
            views.append(view)
            for j, y in enumerate(targets):
                report = shapes.trace(
                    row["time"], row["targets"][y], curve[y], scales[y]
                )
                tests.append({"row": i, "output": j, "tests": report})
                landmarks.append(_peaks(view, y, scales[y]))
        return {
            "targets": targets,
            "contrasts": _contrasts(rows, views, scales, targets),
            "shapes": tests,
            "landmarks": landmarks,
        }
