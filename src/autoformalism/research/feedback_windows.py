"""Localize a secondary response error without naming an event or a channel.

The caller supplies a verified free training replay. All sample ranges are
absolute, half-open indices. Freeze the selected interval before comparing a
new fit. A discrepancy can motivate a numerical probe but cannot establish a
causal path, a structural failure, or a reason to change the public task.
"""

from __future__ import annotations

from math import isfinite

import numpy as np

from autoformalism.research import fit_contrasts, paired_levels, response_shape
from autoformalism.research.fitting_features import _floor
from autoformalism.research.fitting_input_support import _coverage
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.trajectory_function_fitting import _rows

HALF_HEIGHT = 0.5


def _window(t: np.ndarray, error: np.ndarray, start: int, scale: float) -> dict:
    """Contiguous same-signed residual at half height about the largest miss."""
    i = int(np.argmax(abs(error)))
    peak = float(error[i])
    lo, hi = i, i + 1
    if peak:
        above = np.sign(peak) * error >= HALF_HEIGHT * abs(peak)
        while lo and above[lo - 1]:
            lo -= 1
        while hi < len(error) and above[hi]:
            hi += 1
    return {
        "lo": start + lo,
        "hi": start + hi,
        "first_time": float(t[lo]),
        "last_time": float(t[hi - 1]),
        "index": start + i,
        "time": float(t[i]),
        "error": peak,
        "score": abs(peak) / scale,
        "rmse": float(np.sqrt(np.mean(error[lo:hi] ** 2))),
    }


def _channel(t, y, p, start, scale, levels) -> dict:
    """Check local and peak errors in physical units, even on a flat response."""
    peak, predicted = int(np.argmax(abs(y))), int(np.argmax(abs(p)))
    magnitude = float(abs(y[peak]))
    resolution = float(_floor(t, y, scale))
    weak = magnitude <= resolution
    floor = max(resolution, POLICY["max_relative_peak_error"] * magnitude)
    err = p - y
    window = _window(t, err, start, scale)
    amplitude = float(abs(p[predicted]) - magnitude)
    focal = levels["predicted_at_focal_peak"] - levels["observed_at_focal_peak"]
    flags = []
    if weak:
        flags.append("weak_signal")
        levels["relative_change_rmse"] = None
    if abs(window["error"]) > floor:
        flags.append("local_error")
        if window["hi"] - window["lo"] == 1:
            flags.append("isolated_sample")
    if abs(amplitude) > floor:
        flags.append("amplitude_error")
    if not weak and abs(err[peak]) > floor:
        flags.append("own_peak_error")
    if abs(focal) > floor:
        flags.append("focal_peak_error")
    phases = {} if weak else response_shape._phases(y)
    return levels | {
        "flags": flags,
        "scale": scale,
        "floor": floor,
        "resolution": resolution,
        "maximum_error": abs(window["error"]),
        "amplitude_error": amplitude,
        "observed_peak_index": start + peak,
        "observed_peak_time": float(t[peak]),
        "observed_peak": float(y[peak]),
        "predicted_at_observed_peak": float(p[peak]),
        "predicted_peak_index": start + predicted,
        "predicted_peak_time": float(t[predicted]),
        "predicted_peak": float(p[predicted]),
        "window": window,
        "phases": {
            phase: {
                "lo": start + s.start,
                "hi": start + s.stop,
                "rmse": float(np.sqrt(np.mean(err[s] ** 2))),
                "signed_mean": float(np.mean(err[s])),
            }
            for phase, s in phases.items()
        },
    }


def _timing(rows: list, events: dict, pair: dict, scale: float) -> dict:
    """Compare unexposed, resolved interior extrema on the primary channel."""
    if not rows:
        return {"status": "no_input_schedules"}
    name, source = pair["target"], pair["driver"]
    support = _coverage({r.trajectory_id: r.inputs[source] for r in rows})
    if support["rare_ids"] != [pair["on"]]:
        raise ValueError("Inconsistent exposure identity")
    records = []
    for key in sorted(set(events) - set(support["rare_ids"])):
        r = events[key]
        t = np.asarray(r["time"])
        y, p = (np.asarray(r[k][name]) for k in ("observed", "predicted"))
        i = int(np.argmax(abs(y - y[0])))
        sign = np.sign(y[i] - y[0])
        j = int(np.argmax(sign * p))
        if (
            i in (0, len(t) - 1)
            or j in (0, len(t) - 1)
            or min(abs(y[i] - y[0]), sign * (p[j] - p[0])) <= _floor(t, y, scale)
            or np.count_nonzero(y == y[i]) != 1
            or np.count_nonzero(p == p[j]) != 1
        ):
            continue
        records.append(
            {
                "event": key,
                "kind": "peak" if sign > 0 else "dip",
                "observed_time": float(t[i]),
                "predicted_time": float(t[j]),
                "lag": float(t[j] - t[i]),
                "level_error": float(p[i] - y[i]),
            }
        )
    repeated = []
    for kind in ("dip", "peak"):
        for direction, side in (("early", -1), ("late", 1)):
            group = [r for r in records if r["kind"] == kind and side * r["lag"] > 0]
            if len(group) >= 2:
                repeated.append(
                    {
                        "kind": kind,
                        "direction": direction,
                        "events": [r["event"] for r in group],
                        "lag_range": [
                            min(r["lag"] for r in group),
                            max(r["lag"] for r in group),
                        ],
                    }
                )
    return {
        "status": "repeated" if repeated else "no_recurrence",
        "records": records,
        "repeated": repeated,
    }


def assess(
    report: dict, curves: list[dict], scales: dict, *, train: list[dict] | None = None
) -> dict:
    """Rank sustained nonprimary discrepancies by peak absolute error / fit SD.

    One isolated residual is reported but never triggers a refit. The weak
    signal floor suppresses unstable ratios, not large spurious predictions.
    Training inputs are optional for event timing and replay authentication.
    """
    by_id = {row["trajectory_id"]: row for row in curves}
    if (
        not scales
        or any(not isfinite(v) or v <= 0 for v in scales.values())
        or scales != report.get("fit", {}).get("scales", scales)
        or len(by_id) != len(curves)
        or by_id.keys() != report["events"].keys()
        or not all(k.startswith("train_") for k in by_id)
    ):
        raise ValueError("Expected the original training events and fitting scales")
    rows = _rows(train, "train") if train is not None else []
    if rows:
        fit_contrasts._checked_replay(rows, curves, scales)
    if "contrasts" in report:
        contrast = report["contrasts"]
        if train is not None:
            required = [k for k, v in contrast["inputs"].items() if v["required"]]
            scope = fit_contrasts.scope(
                {"required_inputs": required},
                train,
                {k: float(v) for k, v in scales.items()},
            )
            if scope != contrast["scope"]:
                raise ValueError("Training schedules or scales changed")
        if (
            response_shape.assess(report, curves)["pairs"]
            != report["response_shape"]["pairs"]
        ):
            raise ValueError("Stale or incomplete training comparisons")
    pairs = []
    candidates = []
    for pair in report["response_shape"]["pairs"]:
        if not (pair["mandatory"] and pair["informative"]):
            continue
        levels = paired_levels.assess(curves, pair)
        if levels.keys() != scales.keys():
            raise ValueError("Inconsistent target scales")
        primary = pair["target"]
        start = pair["start"]
        on, off = by_id[pair["on"]], by_id[pair["off"]]
        t = np.asarray(on["time"])[start:]
        channels = {}
        for name, level in levels.items():
            y, p = (
                np.subtract(on[k][name], off[k][name])[start:]
                for k in ("observed", "predicted")
            )
            item = _channel(t, y, p, start, float(scales[name]), level)
            channels[name] = item
            flags = item["flags"]
            if (
                name != primary
                and "local_error" in flags
                and "isolated_sample" not in flags
            ):
                candidates.append(
                    {k: pair[k] for k in ("driver", "on", "off", "start")}
                    | {"primary": primary, "target": name}
                    | item["window"]
                )
        pairs.append(
            {
                "pair": pair,
                "channels": channels,
                "unexposed_timing": _timing(rows, by_id, pair, scales[primary]),
            }
        )
    selection = min(
        candidates,
        key=lambda r: (-r["score"], r["driver"], r["on"], r["off"], r["target"]),
        default=None,
    )
    return {
        "training_only": True,
        "causal_attribution": False,
        "status": (
            "no_pair"
            if not pairs
            else "no_secondary"
            if len(scales) == 1
            else "selected"
            if selection
            else "no_mismatch"
        ),
        "selection": selection,
        "pairs": pairs,
        "policy": {
            "ranking": "maximum absolute difference residual / training SD",
            "window": "same sign, contiguous, half-open sample indices",
            "height_fraction": HALF_HEIGHT,
            "minimum_samples": 2,
            "relative_peak_error": POLICY["max_relative_peak_error"],
            "resolution": "fitting_features._floor",
        },
    }
