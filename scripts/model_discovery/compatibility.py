"""Test a saved coordinate against an unknown monotone sensor."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import revise

from . import order_bound


def _located(events: list, lengths: list, a: list, b: list, y: list) -> dict:
    """Add event and zero-based within-event positions to both witnesses."""
    if (
        not events
        or len(events) != len(set(events))
        or len(events) != len(lengths)
        or any(type(v) is not int or v <= 0 for v in lengths)
        or sum(lengths) != len(y)
    ):
        raise ValueError("Incomplete measurement schedule")
    stops = [0, *accumulate(lengths)]
    result = order_bound.sensitivity(a, b, y)
    for variant in ("fixed", "relaxed"):
        for direction in result[variant]["directions"].values():
            for point in direction["pair"] or ():
                idx = point["index"]
                e = bisect_right(stops, idx) - 1
                point.update(event=events[e], sample=idx - stops[e])
    return result


def assess(report: dict, model: dict) -> dict:
    """Check every coordinate, labelling only preregistered participants as such."""
    coarse, fine = model["primary"], model["refined"]
    if coarse["status"] != "ready" or fine["status"] != "ready":
        return {
            "status": "unavailable",
            "primary": coarse["status"],
            "refined": fine["status"],
        }
    a, b = coarse["coordinates"], fine["coordinates"]
    ys = report["observations"]
    if a.keys() != b.keys() or any(
        x["sensors"].keys() != ys.keys() for x in (coarse, fine)
    ):
        raise ValueError("Inconsistent sensor or coordinate coverage")
    out = {}
    for name, y in ys.items():
        link = coarse["sensors"][name]["assignment"]
        if (
            link != fine["sensors"][name]["assignment"]
            or not set(link["eligible"]) <= a.keys()
        ):
            raise ValueError("Changed role assignment")
        out[name] = {
            "status": link["status"],
            "eligible": link["eligible"],
            "coordinates": {
                key: _located(report["events"], report["lengths"], a[key], b[key], y)
                for key in sorted(a)
            },
        }
    return {"status": "ready", "sensors": out}


def run(dest: Path, pin: str, *, verify: bool = False) -> str:
    """Supplement an immutable sensor receipt without changing its models or reading."""
    if dest.is_symlink() or (dest / "compatibility.json").is_symlink():
        raise ValueError("Linked evidence directory or report")
    data = ids.read(dest / "sensors.json", pin)
    with _lock(dest):
        return revise.record(
            dest,
            "compatibility",
            {
                "method": {
                    Path(f).name: ids.sha(Path(f))
                    for f in (__file__, order_bound.__file__)
                },
                "sensors": pin,
                "scope": "conditional_on_saved_coordinates",
                "intervals": "numerical_sensitivity_only",
                "mapping": data["mapping"],
                "models": {
                    k: assess(data, data["models"][k])
                    for k in sorted(data["models"], reverse=verify)
                },
            },
            verify,
        )


def command(args) -> dict:
    return {"compatibility": run(args.dest, args.pin, verify=args.verify)}
