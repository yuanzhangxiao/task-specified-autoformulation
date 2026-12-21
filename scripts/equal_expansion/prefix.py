"""Reporting-only sensitivity to repeated beginnings of the input schedules."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from autoformalism.staged_topology import content_hash

from . import assess, panel, study


def novel(training: list[dict], schedules: list[dict]) -> np.ndarray:
    """Find the first departure from every training history on a common grid.

    Use only supplied inputs, with exact equality for the noiseless simulator.
    Keep all subsequent samples, even after signals happen to coincide again.
    """
    keys = sorted(training[0]["inputs"])
    time = training[0]["time"]

    def signals(row):
        if sorted(row["inputs"]) != keys or row["time"] != time:
            raise ValueError("Input schedule keys or sample times differ")
        return [row["inputs"][key] for key in keys]

    seen = np.array([signals(r) for r in training])
    new = np.array([signals(r) for r in schedules])
    same = np.all(new[:, None, :, :] == seen[None, :, :, :], axis=2)
    mask = ~np.any(np.logical_and.accumulate(same, axis=-1), axis=1)
    mask[:, 0] = False
    if not mask.any(axis=1).all():
        raise ValueError("No novel part in a schedule")
    return mask


def audit(root: Path, data: dict, arms: tuple[str, ...]) -> dict:
    """Rescore frozen trajectories from their first new input sample onward."""
    _, inputs = study.read(root / "prompts", replies=False)
    lengths = Counter()
    values = {name: [] for name in arms}
    for i in range(len(inputs)):
        key = study.case(i)
        record = data[key]
        series = record["series"]
        schedules = panel.simulate(panel.draw()[i], panel.FRESH + i, assess.EVENTS)
        if content_hash(schedules) != record["schedules"]:
            raise ValueError("Changed synthetic schedules")
        mask = novel(inputs[key]["box"]["case"]["rows"], schedules)
        lengths.update((np.argmax(mask, axis=1) - 1).tolist())
        actual = np.asarray(series["observed"])
        for arm in arms:
            draws = []
            for draw in record["draws"].values():
                curve = draw["scores"][arm]["curve"]
                errors = ((series["curves"][curve] - actual) / record["scale"]) ** 2
                draws.append(np.mean((errors * mask).sum(axis=1) / mask.sum(axis=1)))
            values[arm].append(np.mean(draws))
    return {
        "common_after_start": {str(k): n for k, n in sorted(lengths.items())},
        "mean": {k: float(np.mean(v)) for k, v in values.items()},
    }
