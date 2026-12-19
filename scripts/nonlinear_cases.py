"""Replay the fitting side of a sealed comparison, without loading assessment scores.

The archived optimizer left every active coefficient unbounded. Finite boxes
centered on the start describe a separate sensitivity study. No box derived
here licenses skipping the original unbounded recovery.
"""

from __future__ import annotations

from math import inf, isfinite, nextafter
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.fitting_input_support import analyze_support
from autoformalism.research.trajectory_function_fitting import replay_grid
from autoformalism.staged_topology import content_hash
from scripts import matched_locks, recovery_census
from scripts.fit_skip_replay import FITS


def local_box(variant: dict, radius: float) -> dict[str, tuple[float, float]]:
    """Expand each free start by a multiple of its original optimizer scale."""
    if type(radius) not in (int, float) or not isfinite(radius) or radius < 0:
        raise ValueError("Expected a nonnegative finite local radius")
    params = variant["spec"]["formula"]["parameters"]
    free = variant["free"]
    if (
        variant["scope"] != "unbounded_active"
        or free != sorted(set(free))
        or set(free) - params.keys()
    ):
        raise ValueError("Invalid active parameter declaration")
    box = {}
    for name, start in sorted(params.items()):
        if not isfinite(start):
            raise ValueError("Invalid parameter start")
        if name not in free or not radius:
            box[name] = (start, start)
            continue
        # Search.units in staged_fit_search.py. Round both operations out.
        width = nextafter(radius * max(abs(start), 0.01), inf)
        lo, hi = nextafter(start - width, -inf), nextafter(start + width, inf)
        if not isfinite(lo) or not isfinite(hi):
            raise ValueError("Local box overflow")
        box[name] = (lo, hi)
    return box


def _variant(
    v: dict, r: dict, contract: dict, rows: list[dict], steps: int, calls: int
) -> dict:
    """Retain only a protected improvement, matching the archived fallback."""
    spec = v["spec"]
    start = spec["formula"]["parameters"]
    support = analyze_support(contract, spec, rows)
    fixed = support["fixed"]
    free = sorted(start.keys() - fixed.keys())
    fine = replay_grid(steps)[1]
    chosen = r["spec"]
    if (
        (chosen is not None) != (r["status"] in ("refit", "partial"))
        or r["diagnostics"]["free"] != len(free)
        or (free and r["diagnostics"]["optimization_substeps"] != min(fine, 64))
        or not 0 <= r["calls"] <= calls
    ):
        raise ValueError("Recovery and fitting protocol differ")
    before = r["before_nmse"]
    after = r["after_nmse"] if chosen else before
    recovered = chosen["formula"]["parameters"] if chosen else start
    if (
        not isfinite(before)
        or not isfinite(after)
        or not 0 <= after <= before
        or start.keys() != recovered.keys()
        or not all(isfinite(v) for v in recovered.values())
        or any(recovered[name] != value for name, value in fixed.items())
        or (chosen and chosen["graph"] != spec["graph"])
        or (chosen and chosen["formula"] | {"parameters": start} != spec["formula"])
    ):
        raise ValueError("Invalid retained recovery")
    return {
        "id": v["id"],
        "truth": v["truth"],
        "spec": spec,
        "substeps": fine,
        "free": free,
        "scope": "unbounded_active",
        "before": before,
        "after": after,
        "recovered": recovered,
        "calls": r["calls"],
        "status": r["status"],
    }


def _fold(
    label: str, case: dict, archive: Path, source: Path, plan: dict, checksums: list
) -> dict:
    """Decode only the fitting complement and bind its exact warm starts."""
    row = {"rows": [], "scales": {}, "reason": case["reason"], "variants": []}
    if not case["roots"] and not checksums:
        return row
    coverage = sealed_read(source / label / "coverage.json")
    data = case["inputs"]
    if not data["omitted"] or set(data["events"]) & set(data["omitted"]):
        raise ValueError("Invalid training complement")
    contract, rows = matched_locks._input(label.split("/")[0], data, coverage["screen"])
    if [r["trajectory_id"] for r in rows] != data["events"]:
        raise ValueError("Changed training rows")
    row.update(rows=rows, contract=contract, fold_sha256=data["fold_sha256"])
    for i, (root, checksum) in enumerate(zip(case["roots"], checksums, strict=True)):
        model = root["model"]
        fit = model["fit"]
        panel = sealed_read(archive / label / str(i) / "pool.json")
        if (
            panel["artifact_sha256"] != checksum
            or panel["plan"] != plan["artifact_sha256"]
            or panel["label"] != label
            or panel["names"] != root["names"]
            or panel["model"] != model["artifact_sha256"]
            or model["contract"] != contract
            or fit["scales"] != case["roots"][0]["model"]["fit"]["scales"]
        ):
            raise ValueError("Unbound training fit")
        row["scales"] = fit["scales"]
        for variant, receipt in zip(
            panel["bank"]["variants"], panel["recovery"], strict=True
        ):
            row["variants"].append(
                _variant(
                    variant, receipt, contract, rows, fit["rk4_substeps"], plan["calls"]
                )
            )
    return row


def load(archive: Path, source: Path, orion: Path, previous: Path) -> dict:
    """Return the fitting cells, including abstentions, in archived variant order."""
    root = archive / "fits"
    lock = sealed_read(root / "locked.json")
    plan = sealed_read(root / "plan.json")
    if (
        lock["artifact_sha256"] != FITS
        or plan["artifact_sha256"] != lock["plan"]
        or plan["training_only"] is not True
    ):
        raise ValueError("Unrecognized fitting lock")
    cases = recovery_census.inventory(source, orion, previous)
    if plan["inputs"] != content_hash(cases) or lock["choices"].keys() != cases.keys():
        raise ValueError("Training inventory changed")
    return {
        name: _fold(name, case, root, source, plan, lock["choices"][name])
        for name, case in sorted(cases.items())
    }
