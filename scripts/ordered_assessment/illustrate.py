"""Inspect locked forecasts after scoring. No example enters a statistical gate."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from scripts.orion_assessment import systems

from . import numerics, storage, transfer


def pair(x, u):
    """Show the largest available difference in commands, independent of outcomes."""

    def span(i, j):
        return float(np.max(abs(x[i, u] - x[j, u])))

    indices = list(combinations(range(len(x)), 2))
    matches = [
        (i, j)
        for i, j in indices
        if np.array_equal(x[i, 1 - u], x[j, 1 - u]) and span(i, j) > 0
    ]
    i, j = max(matches or indices, key=lambda ab: span(*ab))
    if abs(x[i, u]).max() < abs(x[j, u]).max():
        i, j = j, i
    return i, j, bool(matches)


def examples(panel):
    designs = {m["name"]: d for d in panel.designs for m in d["members"]}
    cfg = storage.settings()
    results = {}
    for key, info in panel.truth.items():
        packet = panel.packet(key)
        m, a, start, design = transfer.prep(packet, cfg)
        issued = panel.issued[key]
        if transfer.issue(m, a, start, design) != issued:
            raise ValueError("Cannot illustrate a different predictor")
        d = designs[key]
        u = packet["query"]
        raw = packet["b"]
        x, y = np.array(raw["x"]), np.array(raw["y"])
        i, j, match = pair(x, u)
        actual = systems.response(d, info["label"], x)
        ref = (actual[:, 1:] - start).ravel() / packet["sd"]
        ceiling = numerics.ceiling(m.test, ref)
        fits = {}
        for branch, w in zip(m.bank.models, issued["position"], strict=True):
            mu = branch.forecast @ np.asarray(w)
            levels = start + packet["sd"] * mu.reshape(len(x), -1)
            fits[branch.label] = [0.0, *(levels[i] - levels[j]).tolist()]
        delta = x[i, u] - x[j, u]
        same = (delta == 0) & np.logical_or.accumulate(delta != 0)
        if (
            match
            and info["label"] == "C"
            and np.any(actual[i, same] != actual[j, same])
        ):
            raise ValueError("A current-only pair retained a true memory")
        q = panel.details[key]
        results[key] = {
            "id": key,
            **info,
            "query": u,
            "events": [i, j],
            "matched": match,
            "sd": packet["sd"],
            "time": packet["time"],
            "command": delta.tolist(),
            "measured": (y[i] - y[j]).tolist(),
            "clean": (actual[i] - actual[j]).tolist(),
            "predicted": fits,
            "oracle_bounds": ceiling,
            "returns": np.flatnonzero(same).tolist(),
            "params": {k: d[k] for k in ("rival_rate", "rate", "gain", "start")},
            **{
                k: q[k]
                for k in (
                    "dimensions",
                    "submission",
                    "ranks",
                    "raw",
                    "fit",
                    "withhold",
                    "family_p",
                    "decisions",
                )
            },
        }
    return results
