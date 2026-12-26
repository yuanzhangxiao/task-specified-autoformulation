"""Measured responses complement rate partials. Use full training replays only."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from scripts.efficient_assessment import pilot_check, witnesses

from .issue import METHODS
from .public import Brief


def matched_starts(rows: list[dict], issued: list[dict]) -> list[dict]:
    """First finite changes when just one observed initial value differs."""
    out = []
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if any(a[k] != b[k] for k in ("time", "inputs", "covariates", "auxiliaries")):
            continue
        different = [
            k for k in a["targets"] if a["targets"][k][0] != b["targets"][k][0]
        ]
        if len(different) != 1:
            continue
        src = different[0]
        scale = a["targets"][src][0] - b["targets"][src][0]
        for k in a["targets"]:
            if k == src:
                continue
            report = {
                "pair": [i, j],
                "source": src,
                "target": k,
                "change_in_start": scale,
                "time": a["time"][1],
                "observed": a["targets"][k][1] - b["targets"][k][1],
            }
            for arm in METHODS:
                p, q = (issued[v]["arms"][arm]["predicted"][k] for v in (i, j))
                report[arm] = p[1] - q[1]
            out.append(report)
    return out


def _episode(t: list, values: list, start: int, end: int):
    """Measure a return before release. No credit for a flat response."""
    section = np.array(values[start : end + 1]) - values[start]
    peak = int(np.argmax(abs(section)))
    height = float(section[peak])
    tail = float(section[-1])
    return {
        "height": height,
        "peak": t[peak + start],
        "tail": tail,
        "remaining": abs(tail / height) if height else None,
    }


def sustained(rows: list[dict], issued: list[dict]) -> list[dict]:
    """First isolated monotone move, followed by a genuinely held new level.

    Require an observed start, all other supplied channels fixed, at least
    two constant intervals and a run of at least 10% of the observation
    horizon. Keep the magnitude and direction rather than a pass threshold.
    """
    out = []
    for j, r in enumerate(rows):
        signals = r["inputs"] | r["auxiliaries"]
        t = r["time"]
        moving = [s for s in signals if np.ptp(signals[s]) > 0]
        if len(moving) != 1:
            continue
        (src,) = moving
        x = signals[src]
        moving_at = np.flatnonzero(np.diff(x))
        start = int(moving_at[0])
        k = start + 1
        while k < len(t) - 1 and x[k + 1] != x[k]:
            k += 1
        end = k
        while end < len(t) - 1 and x[end + 1] == x[k]:
            end += 1
        delta = x[k] - x[start]
        if not delta or np.any(np.sign(delta) * np.diff(x[start : k + 1]) < 0):
            continue
        if end - k < 2 or t[end] - t[k] < 0.1 * (t[-1] - t[0]):
            continue
        for y, v in r["targets"].items():
            row = {
                "event": j,
                "source": src,
                "target": y,
                "step": delta,
                "onset": t[start],
                "plateau": t[k],
                "last": t[end],
                "observed": _episode(t, v, start, end),
            }
            for name in METHODS:
                row[name] = _episode(
                    t, issued[j]["arms"][name]["predicted"][y], start, end
                )
            out.append(row)
    return out


def inspect(brief: Brief, rows: list[dict], forecasts: list[dict]) -> dict:
    """Reuse strongest contrasts at the exact same times for every policy."""
    diag = witnesses.diagnostic(brief.task, rows)
    by_arm = {}
    for name in METHODS:
        # Historical replay helper uses three field names. Feed it the same
        # prediction in every position and retain the primary check only.
        panel = []
        for i, r in enumerate(forecasts):
            p = r["arms"][name]
            record = p | {
                "status": "forecast",
                "fallback": p["fallback"] or not p["scientific_eligible"],
            }
            panel.append({"index": i, "arms": dict.fromkeys(pilot_check.ARMS, record)})
        fixed = pilot_check.replay(rows, panel, diag)
        by_arm[name] = {
            key: {kk: vv for kk, vv in value.items() if kk != "arms"}
            | {"response": value.get("arms", {}).get("pipeline")}
            for key, value in fixed.items()
        }
    return {
        "contrasts": by_arm,
        "starts": matched_starts(rows, forecasts),
        "sustained": sustained(rows, forecasts),
    }
