"""Descriptive checks for previously issued forecasts, never for selecting an edit."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import fit_contrasts, fitting_features
from scripts.graph_release import release

from . import measure


def excursion(row: dict, forecast: dict, scales: dict) -> dict:
    """Evaluate each target's largest excursion relative to its observed start."""
    t = np.asarray(row["time"])
    result = {}
    for name, observed in row["targets"].items():
        y = np.asarray(observed) - observed[0]
        f = np.asarray(forecast[name]) - observed[0]
        if np.max(abs(y)) <= fitting_features._floor(t, y, scales[name]):
            result[name] = None
        else:
            result[name] = measure.shape(t, y, f)
    return result


def check_omitted(rows: list, forecasts: dict, contract: dict, scales: dict) -> dict:
    """Accept a single decision and its omitted observations, never pooled replays."""
    if len({v["fold"] for v in forecasts.values()}) != 1:
        raise ValueError("Cannot contrast predictions from different fits")
    lookup = {r["trajectory_id"]: r for r in rows}
    curves, events = {}, {}
    for event, item in forecasts.items():
        if (
            event != item["event"]
            or event not in lookup
            or item["status"] != "forecast"
        ):
            raise ValueError("Expected issued events from one fitted model")
        row = lookup[event]
        curves[event] = {
            "trajectory_id": event,
            "time": row["time"],
            "observed": row["targets"],
            "predicted": item["predicted"],
        }
        shapes = excursion(row, item["predicted"], scales)
        visible = [v for v in shapes.values() if v is not None]
        events[event] = {
            "nmse": item["nmse"],
            "per_target": item["per_target"],
            "route": item["route"],
            "excursions": shapes,
            "all_visible": len(visible) == len(shapes),
            "time_and_magnitude": bool(visible)
            and all(v["timing_ok"] and v["magnitude_ok"] for v in visible),
        }
    pairs = []
    if len(curves) > 1:
        report = fit_contrasts.assess(
            contract, [lookup[k] for k in curves], list(curves.values()), scales
        )
        pairs = [
            measure.annotate(q, curves, scales[q["target"]]) for q in report["pairs"]
        ]
    return {"events": events, "pairs": pairs}


def counts(records: list[dict], limit: float = 0.1) -> dict:
    events = [e for rec in records for e in rec["events"].values()]
    pairs = [q for rec in records for q in rec["pairs"]]
    return {
        "issued": len(events),
        "routes": dict(Counter(e["route"] for e in events)),
        "event_mean": sum(e["nmse"] <= limit for e in events),
        "every_target": sum(max(e["per_target"].values()) <= limit for e in events),
        "visible_on_all_targets": sum(e["all_visible"] for e in events),
        "time_and_magnitude_all_observable": sum(
            e["time_and_magnitude"] and e["all_visible"] for e in events
        ),
        "joint_all_targets": sum(
            e["time_and_magnitude"]
            and e["all_visible"]
            and max(e["per_target"].values()) <= limit
            for e in events
        ),
        "pair_outputs": len(pairs),
        "informative": sum(q["informative"] for q in pairs),
        "adequate": sum(q["adequate"] for q in pairs),
        "resolved": sum(q["resolved"] for q in pairs),
        "clean_informative": sum(
            q["informative"] and not q["changed_auxiliaries"] for q in pairs
        ),
        "clean_resolved": sum(
            q["resolved"] and not q["changed_auxiliaries"] for q in pairs
        ),
    }


def original(root: Path, folder: Path) -> dict:
    """Verify each referenced training receipt before descriptive scoring."""
    saved = sealed_read(root / "summary.json")
    records = {}
    for name, case in sorted(saved["cases"].items()):
        _, rows = release.packet(folder / name)
        for split, receipt in sorted(case["fits"].items()):
            forecasts = {
                k: v
                for k, v in case["events"].items()
                if v["fold"] == split and v["status"] == "forecast"
            }
            if not forecasts:
                continue
            ex = sealed_read(root / name / split / "export.json")
            if ex["artifact_sha256"] != receipt["artifact_sha256"]:
                raise ValueError("Wrong receipt")
            model = ex["payload"]["choice"]["model"]
            records[f"{name}/{split}"] = check_omitted(
                rows, forecasts, model["contract"], model["fit"]["scales"]
            )
    return {
        "source": saved["artifact_sha256"],
        "counts": counts(list(records.values())),
        "folds": records,
    }
