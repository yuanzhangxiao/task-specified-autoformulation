"""Diagnose early T2 peaks by changing only the training objective."""

from __future__ import annotations

from statistics import median

import numpy as np

from autoformalism.research.revision_search import ResponseObjective

OFFSETS = (-20, -10, 10, 20)
WEIGHT = 0.1
FACTOR = 1.1


class PeakObjective(ResponseObjective):
    """Compare observed changes around each meal peak, equally across doses."""

    def __init__(self, engine, item: dict, timing: dict):
        super().__init__(engine, item)
        windows = {}
        cursor = 0
        for row in engine.rows:
            windows[row.trajectory_id] = (cursor, np.asarray(row.time))
            cursor += len(row.time)
        if timing["events"].keys() != windows.keys() or not timing["groups"]:
            raise ValueError("Expected nonempty fitting peak evidence")
        indices, weights = [], []
        for group in timing["groups"].values():
            ids = group["events"]
            weight = WEIGHT * engine.obs.size / len(timing["groups"]) / len(ids)
            for key in ids:
                event = timing["events"][key]
                start, time = windows[key]
                center = event["observed_time"]
                grid = center + np.asarray([0, *OFFSETS])
                loc = np.searchsorted(time, grid)
                levels = engine.obs[self.channel, start : start + len(time)]
                onset = np.searchsorted(time, event["meal_onset_min"])
                if (
                    min(grid) < event["meal_onset_min"]
                    or max(loc) >= len(time)
                    or not np.array_equal(time[loc], grid)
                    or levels[loc[0]] != max(levels[onset:])
                ):
                    raise ValueError("Unavailable fitting peak neighborhood")
                indices.append(start + loc)
                weights.append(np.sqrt(weight / len(OFFSETS)))
        self.indices = np.asarray(indices)
        self.weights = np.asarray(weights)[:, None]
        self.size += len(indices) * len(OFFSETS)

    def residual(self, errors: np.ndarray, protect: bool) -> np.ndarray:
        base = super().residual(errors, protect)
        if not protect:
            return base
        window = errors[self.channel, self.indices]
        changes = (window[:, 1:] - window[:, :1]) * self.weights
        return np.concatenate([base, changes.ravel()])


def timing_mae(timing: dict) -> float | None:
    """Median across doses of median absolute peak-time error across shifts."""
    values = []
    for group in timing["groups"].values():
        errors = [timing["events"][k]["error_minutes"] for k in group["events"]]
        if None in errors:
            return None
        values.append(median(map(abs, errors)))
    return median(values) if values else None


def check(prior: dict, fit: dict, before: list[dict], after: list[dict]) -> dict:
    """Require both branches, measurable peaks and preserved fitting events."""
    if len(before) != 2 or len(after) != 2:
        raise ValueError("Expected two timing reviews")
    old = prior["metrics"]["by_event"]
    new = fit["metrics"]["by_event"]
    if old.keys() != new.keys():
        raise ValueError("Different fitting events")
    regressed = sorted(k for k in old if new[k] > FACTOR * old[k] + 1e-12)
    improved = []
    for a, b in zip(before, after, strict=True):
        ma = timing_mae(a["timing"])
        mb = timing_mae(b["timing"]) if b["timing"] else None
        improved.append(ma is not None and mb is not None and mb < ma)
    stable = fit["reliable"] and all(b["passed"] for b in after)
    return {
        "regressions": regressed,
        "timing_improved": improved,
        "stable": stable,
        "supported": stable and all(improved) and not regressed,
    }
