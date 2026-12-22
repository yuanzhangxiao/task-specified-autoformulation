"""Describe peak timing and dip depth after the three policies are locked."""

from __future__ import annotations

from statistics import fmean

from .results import ARMS


def _compare(event, name, key, arm, mark, scale):
    y = event["observed"][name]
    p = event["forecast"][arm][name]
    times = event["time"]
    if not len(y) == len(p) == len(times):
        raise ValueError("Feature vectors have different lengths")
    a, b = y.index(max(y)), p.index(max(p))
    if times[a] != mark["observed_max_time"] or times[b] != mark["predicted_max_time"]:
        raise ValueError("Inconsistent maximum time")
    use = 0 < a < len(y) - 1 and y.count(y[a]) == 1
    pair, actual = mark["observed_pair"], mark["predicted_pair"]
    depth = None
    if pair:
        i, j, k = pair["indices"]
        if (
            not 0 < i < j < k == a
            or not y[i] > y[j] < y[k]
            or [times[i], times[j], times[k]] != pair["times"]
            or y[i] - y[j] != pair["depth"]
        ):
            raise ValueError("Inconsistent observed dip")
        depth = p[i] - p[j]
        if bool(actual and p[i] > p[j] < p[k]) != mark["reversal_retained"]:
            raise ValueError("Inconsistent retention flag")
    return {
        "variant": key,
        "event": event["id"],
        "target": name,
        "arm": arm,
        "interior_unique": use,
        "observed_max_time": times[a],
        "predicted_max_time": times[b],
        "abs_timing_fraction": abs(times[a] - times[b]) / (times[-1] - times[0])
        if use
        else None,
        "abs_peak_level_sd": abs(p[b] - y[a]) / scale if use else None,
        "abs_end_error_sd": abs(p[-1] - y[-1]) / scale,
        "observed_first_time": pair["times"][0] if pair else None,
        "observed_trough_time": pair["times"][1] if pair else None,
        "predicted_first_time": actual["times"][0] if actual else None,
        "predicted_trough_time": actual["times"][1] if actual else None,
        "observed_drop": pair["depth"] if pair else None,
        "drop_at_observed_times": depth,
        "drop_at_predicted_times": actual["depth"] if actual else None,
        "retained": mark.get("reversal_retained"),
    }


def measurements(table):
    """Include every output and score the same observed intervals for every arm."""
    out = []
    for index, case in enumerate(table):
        key = f"v{index:02d}"
        cases = {"parent": case["parent"]["base"], **case["arms"]}
        for arm in ARMS:
            report = cases[arm]["review"]["report"]
            source = report["landmarks"]
            marks = {(m["trajectory_id"], m["target"]): m for m in source}
            if len(marks) != len(source):
                raise ValueError("Repeated event and target")
            for ev in case["curves"]:
                for name, scale in case["scales"].items():
                    mark = marks.pop((ev["id"], name))
                    out.append(
                        _compare(ev, name, key, arm, mark, scale)
                        | {"nmse": report["events"][ev["id"]][name]}
                    )
            if marks:
                raise ValueError("Missing event or target")
    return out


def aggregate(rows):
    result = {}
    for k in ARMS:
        subset = [r for r in rows if r["arm"] == k]
        inside = [r for r in subset if r["interior_unique"]]
        kept = [r for r in subset if r["retained"]]
        result[k] = {
            "n": len(subset),
            "interior": len(inside),
            "mean_time": fmean(r["abs_timing_fraction"] for r in inside)
            if inside
            else None,
            "mean_peak": fmean(r["abs_peak_level_sd"] for r in inside)
            if inside
            else None,
            "mean_end": fmean(r["abs_end_error_sd"] for r in subset),
            "retained": len(kept),
            "weak_aligned": sum(
                r["drop_at_observed_times"] < 0.5 * r["observed_drop"] for r in kept
            ),
            "weak_peak": sum(
                r["drop_at_predicted_times"] < 0.5 * r["observed_drop"] for r in kept
            ),
        }
    return result


def smallest_retained_drop(rows):
    """Show a lower-error event retaining the ordering but losing dip amplitude."""

    def key(r):
        return r["variant"], r["event"], r["target"]

    def ratio(r):
        return r["drop_at_observed_times"] / r["observed_drop"]

    a = {key(r): r for r in rows if r["arm"] == "A" and r["retained"]}
    choices = [
        r
        for r in rows
        if r["arm"] == "B"
        and r["retained"]
        and key(r) in a
        and ratio(r) < ratio(a[key(r)])
        and r["nmse"] < a[key(r)]["nmse"]
    ]
    if not choices:
        return []
    case, event, target = key(min(choices, key=ratio))
    return [
        {
            "label": "Shallower dip",
            "case": case,
            "event": event,
            "target": target,
            "focus_dip": True,
        }
    ]
