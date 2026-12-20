"""Optional cold fitting for the whole-command graph comparison."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.graph_extrapolation import plateau
from scripts.graph_release import locks
from scripts.orion_grouped import cold, design
from scripts.orion_nested import model as nested

from .commands import FOLDER, KEYS


def identity():
    return {"cold": cold.identity(), "code": content_hash(Path(__file__).read_text())}


def _on_segment(path, rows, k):
    plateau.solve(path, KEYS[k], rows)
    return cold.read(path, rows, k)


def endpoints(root, mode, bundle, rows):
    """Use exactly the full fits already chosen by the public role reader."""
    if mode == "segments":
        if design.evidence(rows) != "segment":
            return None
        return {k: _on_segment(root / FOLDER / "outer" / k, rows, k) for k in KEYS}
    if mode != "whole":
        raise ValueError("Ineligible training problem")
    known = {"v3": root / "panel/oscillator", "v4": root / "selection/cycle"}
    fits = nested.outer_fits(rows, known)
    if (
        fits["v3"]["model"] != bundle[0]["stable"]
        or fits["v4"]["model"] != bundle[-1]["model"]
    ):
        raise ValueError("Mismatched whole training endpoints")
    return fits


def compare(directory, rows, outer):
    """Only drop the numerical comparison on documented lack of evidence."""
    if any("failure" in f["model"] for f in outer.values()):
        return None, "incomplete_outer_pair"
    try:
        layout, work = design.design(rows)
    except ValueError as error:
        if str(error) in {
            "Need three varying command groups",
            "Need constant preparation and three varying command groups",
            "Insufficient sustained evidence in an inner complement",
            "Ambiguous varying input at grouping precision",
            "Unexcited input or constant output",
            "Schedule too short for grouping precision",
        }:
            return None, str(error)
        raise
    base = directory / "cold"
    hashes = cold.fit(base, work, 1)
    fits = {}
    for key, subset in work.items():
        fits[key] = {k: cold.read(base / key / k, subset, k) for k in KEYS}
        if {k: x["receipt"] for k, x in fits[key].items()} != hashes[key]:
            raise ValueError("Changed inner fit receipt")
    token = content_hash(
        [sealed_read(directory / "plan.json")["artifact_sha256"], layout, hashes]
    )
    predictions = locks.stage(
        directory, "inner", token, lambda: nested.inner_requests(rows, layout, fits)
    )
    comparison = nested.decide(rows, layout, predictions, outer)
    reason = (
        "predictive_comparison"
        if comparison["choices"]["nested"]
        else "incomplete_inner_predictions"
    )
    return comparison, reason
