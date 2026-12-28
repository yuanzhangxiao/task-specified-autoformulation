"""Conditional physical interpretation after a sealed, independently linked audit."""

from __future__ import annotations

from bisect import bisect_right
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.verification_feedback import revise

from . import contrast_design, sensors, unit_bounds


def source() -> dict:
    return {
        Path(f).name: ids.sha(Path(f))
        for f in (__file__, unit_bounds.__file__, contrast_design.__file__)
    }


def _locate(bounds: dict, a, b, y, events: list, stops: list) -> None:
    for point in bounds["witness"]:
        i = point["index"]
        if i == -1:
            point.update(basis="zero_error_floor")
            continue
        j = bisect_right(stops, i) - 1
        point.update(
            event=events[j],
            sample=i - stops[j],
            lower=float(a[i]),
            upper=float(b[i]),
            reading=float(y[i]),
        )


def coordinate(x, other, y, events, lengths, limit: float | None) -> dict:
    """Test the same positive scale on all observations jointly."""
    stops = list(accumulate(lengths, initial=0))
    if (
        len(events) != len(lengths)
        or len(events) != len(set(events))
        or stops[-1] != len(y)
    ):
        raise ValueError("Different measurement schedule")
    a = unit_bounds.estimate(x, x, y, limit)
    _locate(a, x, x, y, events, stops)
    try:
        bounds = contrast_design.intervals(x, other, lengths)
    except FloatingPointError:
        return {"fixed": a, "relaxed": None, "status": "interval_range_unavailable"}
    low = np.concatenate([v[0] for v in bounds])
    high = np.concatenate([v[1] for v in bounds])
    b = unit_bounds.estimate(low, high, y, limit)
    _locate(b, low, high, y, events, stops)
    if Fraction(a["error"]["exact"]) < Fraction(b["error"]["exact"]):
        raise ArithmeticError("Relaxation increased the error floor")
    if not a["informative"]:
        status = "constant_sensor"
    elif limit is None:
        status = "no_declared_error"
    elif a["query"]["possible"]:
        if not b["query"]["possible"]:
            raise ArithmeticError("Gain lost under relaxation")
        status = "compatible_at_fixed_samples"
    elif b["query"]["possible"]:
        status = "sensitive_to_resolution"
    else:
        status = "incompatible_under_bands"
    return {"fixed": a, "relaxed": b, "status": status}


def _eligible(info: dict, links: list, available: set) -> list:
    """Require the same coordinate for every mandatory role of one sensor."""
    witnesses = info["roles"]
    if [w["binding"] for w in witnesses] != links:
        raise ValueError("Changed physical reading")
    common = available.copy() if links else set()
    for w in witnesses:
        if w["eligible"] and w["status"] != "consistent":
            raise ValueError("Invalid actor assignment")
        common.intersection_update(w["eligible"])
    if sorted(common) != info["eligible"]:
        raise ValueError("Changed participant")
    return sorted(common)


def assess(report: dict, model: dict, limits: dict) -> dict:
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
        d["sensors"].keys() != ys.keys() for d in (coarse, fine)
    ):
        raise ValueError("Mismatched coordinate or sensor coverage")
    results = {}
    for key, y in ys.items():
        info = coarse["sensors"][key]["assignment"]
        if info != fine["sensors"][key]["assignment"]:
            raise ValueError("Changed actor across resolutions")
        links = report["references"][key]["links"]
        names = _eligible(info, links, set(a))
        candidates = {
            z: coordinate(
                a[z], b[z], y, report["events"], report["lengths"], limits.get(key)
            )
            for z in names
        }
        flags = {row["status"] for row in candidates.values()}
        if not links:
            verdict = "no_independent_link"
        elif not candidates:
            verdict = "no_common_participant"
        elif "compatible_at_fixed_samples" in flags:
            verdict = "at_least_one_compatible"
        elif flags == {"incompatible_under_bands"}:
            verdict = "all_incompatible_under_bands"
        elif len(flags) == 1:
            verdict = next(iter(flags))
        else:
            verdict = "unresolved"
        results[key] = {
            "conditional": verdict,
            "roles": links,
            "coordinates": candidates,
        }
    return {"status": "ready", "sensors": results}


def allowances(path: Path | None, pin: str, keys: set) -> dict:
    if path is None:
        return {}
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65_536:
        raise ValueError("Expected a bounded error specification")
    request = read_json(path)
    ids.exact(request, {"version", "sensors", "absolute_error"})
    x = request["absolute_error"]
    if (
        type(request["version"]) is not int
        or request["version"] != 1
        or request["sensors"] != pin
        or not isinstance(x, dict)
        or not x
        or not x.keys() <= keys
    ):
        raise ValueError("Different readings or empty limits")
    for v in x.values():
        unit_bounds.validate_limit(v)
    return x


def run(
    audit: Path,
    pin: str,
    dest: Path,
    *,
    limits: Path | None = None,
    verify: bool = False,
) -> dict:
    """Skip any unbound role and preserve the original model and endorsement."""
    if (
        dest.is_symlink()
        or audit.is_symlink()
        or dest.resolve().is_relative_to(audit.resolve())
        or (dest / "units.json").is_symlink()
    ):
        raise ValueError("Use a dedicated audit output directory")
    report = ids.read(audit / "sensors.json", pin)
    names = report["observations"].keys()
    known = {v for targets in report["mapping"].values() for v in targets.values()}
    if (
        report["method"] != sensors.sources()
        or report["references"].keys() != names
        or report["models"].keys() != known
    ):
        raise ValueError("Changed sensor implementation or roster")
    tolerances = allowances(limits, pin, names)
    with _lock(dest):
        data = {
            "selection": report["selection"],
            "sensors": pin,
            "method": source(),
            "absolute_error": tolerances,
            "mapping": report["mapping"],
            "interpretation": "one_positive_scale_no_intercept",
            "physical_identity": "unestablished",
            "intervals": "numerical_sensitivity_only",
            "models": {
                k: assess(report, report["models"][k], tolerances)
                for k in sorted(known, reverse=verify)
            },
        }
        tag = revise.record(dest, "units", data, verify)
        return ids.read(dest / "units.json", tag)


def command(args) -> dict:
    info = run(args.audit, args.pin, args.dest, limits=args.limits, verify=args.verify)
    return {
        "units": info[ids.DIGEST],
        "physical_identity": info["physical_identity"],
        "conditional": {
            k: {s: v["conditional"] for s, v in r.get("sensors", {}).items()}
            for k, r in info["models"].items()
        },
    }
