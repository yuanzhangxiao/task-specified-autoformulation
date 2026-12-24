"""Visualize the fitted state and fixed-coefficient substitutions on training events."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, review
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.protected_rehearsal import predict

from . import conditional, explain, probe


def revised_transfer(saved: dict, option: dict, schedules: list[dict]):
    """Recover a fitted one-driver filter only after confirming the exact receiver."""
    rec, rule = saved["record"], saved["rule"]
    state = rec["equations"]["symbols"][option["state"]]
    driver, target, sign = option["link"]
    local = [
        r
        for r in saved["roles"]
        if (r["state"], r["driver"], r["target"], r["sign"])
        == (state, driver, target, sign)
    ]
    if len(local) != 1:
        raise ValueError("Missing or ambiguous signed contribution")
    team, _ = predict.bind(rec, rule, saved["proof"], schedules)
    law = numeric.bundle(team, rule["model"])
    info = explain.transfer(law, schedules, driver, state, target)
    if not info:
        return None
    if info["direct_slope"] is not None and info["direct_slope"] * sign <= 0:
        raise ValueError("Physical units reversed a verified direction")
    starts = [
        info["origin"] + info["scale"] * row.start[law.levels.index(state)]
        for row in law.schedules
    ]
    return info | {
        "start_range": [float(min(starts)), float(max(starts))],
        "clamp": conditional.coefficients(law, info),
    }


def physical(law, fine, item: dict) -> np.ndarray:
    """Confirm the affine level conversion, including every event reset."""
    k = law.levels.index(item["hidden"])
    m = fine.levels[:, k]
    starts = np.cumsum([0] + [len(s.signals) for s in law.schedules])
    if len(m) != starts[-1] or not np.allclose(
        m[starts[:-1]], [s.start[k] for s in law.schedules], rtol=1e-11, atol=1e-11
    ):
        raise ValueError("Invalid state coordinate or event alignment")
    return m * item["scale"] + item["origin"]


def reproduce(team, rule: dict, events: list[dict], panel: dict) -> dict:
    """Only the measured start enters each replay. Reuse the locked probe decisions."""
    n = rule["parts"]
    law = numeric.bundle(team, rule["model"])
    model = numeric.Engine(law, n)()
    base = review.split(events, law.targets, model.y)
    result = {}
    for item in panel["states"]:
        tag = item["hidden"]
        z = physical(law, model, item)
        if tag in result:
            if result[tag]["driver"] != item["driver"]:
                raise ValueError("Two physical coordinates for one hidden state")
            continue
        substituted = {}
        for kind in ("hold", "instant"):
            scores = panel["changes"][tag][kind]
            if scores["nmse"] is None:
                continue
            swap = numeric.Engine(probe.intervene(law, item, kind), n)()
            substituted[kind] = review.split(events, law.targets, swap.y)
        result[tag] = {
            "driver": item["driver"],
            "filtered": [r["z"] for r in review.split(events, ["z"], z[:, None])],
            "alternatives": substituted,
        }
    return {"model": base, "series": result}


def checked(value: dict, case: dict, curves: dict) -> dict:
    """Never mix independent forecasts with the series shown beside them."""
    names = case["names"]
    original = curves["predictions"][case["train"]["arms"]["frozen"]]
    for actual, expected in zip(value["model"], original, strict=True):
        for src, obs in actual.items():
            if not np.allclose(obs, expected[names[src]], rtol=1e-7, atol=1e-8):
                raise ValueError("State replay differs from the frozen training curve")
    shown = {}
    for hidden, row in value["series"].items():
        alt = {}
        for k, batches in row["alternatives"].items():
            check = case["probe"]["changes"][hidden][k]
            curves_by_name = []
            for batch in batches:
                curves_by_name.append({names[t]: vals for t, vals in batch.items()})
            for key, target in check["per_target"].items():
                scale = case["scales"][names[key]]
                errors = [
                    np.mean(
                        ((np.asarray(x[names[key]])[1:] - y[names[key]][1:]) / scale)
                        ** 2
                    )
                    for x, y in zip(curves_by_name, curves["truth"], strict=True)
                ]
                if not math.isclose(
                    float(np.mean(errors)), target, rel_tol=1e-5, abs_tol=1e-8
                ):
                    raise ValueError("Probe score and displayed scenarios disagree")
            alt[k] = curves_by_name
        shown[hidden] = {"filtered": row["filtered"], "alternatives": alt}
    return shown


def series(root, name, team, rule, events, panel):
    """Cache the illustrative replay without affecting any selection or score."""
    path = root / "visuals" / name / ids.sha(Path(__file__))[:16]
    with _lock(path):
        pin = content_hash([ids.sha(Path(__file__)), panel, rule, events])
        return locks.stage(
            path, "curves", pin, lambda: reproduce(team, rule, events, panel)
        )
