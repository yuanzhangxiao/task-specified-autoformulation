"""Exact information limits for a finite public training design.

Group observations by the inputs an allowed predictor could actually see.
A group mean minimizes weighted squared loss. Its midrange minimizes maximum
absolute error. The two limits are separate and need not be attained together.
Neither construction is a recommendation to forecast by table lookup.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
from math import fsum
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score
from scripts.graph_release import locks, release

from . import cohort, sheets


def groups(rows: list[dict], driver: str | None, current: bool = False) -> list:
    """Intern complete prefixes. Never include future signals in an earlier key."""
    if driver is not None and driver not in rows[0]["inputs"]:
        raise ValueError("Unknown external input")
    if current and driver is None:
        raise ValueError("Current-only restriction requires a driver")
    nodes, table = {}, defaultdict(list)
    for i, row in enumerate(rows):
        series = row["inputs"] | row["auxiliaries"]
        # Never interpret a different start as a clean intervention.
        starts = tuple(sorted((k, v[0]) for k, v in (series | row["targets"]).items()))
        start = (row["time"][0], starts, tuple(sorted(row["covariates"].items())))
        node = nodes.setdefault(("start", start), len(nodes))
        kept = sorted(series.keys() - {driver})
        for j, t in enumerate(row["time"][1:], start=1):
            state = (node, t, tuple(series[k][j] for k in kept))
            node = nodes.setdefault(state, len(nodes))
            key = node, series[driver][j] if current else None
            table[key].append((i, j))
    return [group for group in table.values() if len(group) > 1]


def _target(rows: list[dict], blocks: list, name: str, scale: float) -> dict:
    """Raw units for each output. Compute differences before squaring."""
    costs = []
    gap = Fraction(0)
    where = None
    for block in blocks:
        values = [float(rows[i]["targets"][name][j]) for i, j in block]
        weights = [1 / (len(rows[i]["time"]) - 1) for i, _ in block]
        lo = min(values)
        hi = max(values)
        if hi == lo:
            continue
        # Center first to retain precision for a small spread on a large level.
        diff = [v - lo for v in values]
        av = fsum(x * w for x, w in zip(diff, weights, strict=True)) / fsum(weights)
        costs.extend(w * (x - av) ** 2 for x, w in zip(diff, weights, strict=True))
        candidate = Fraction(hi) - Fraction(lo)
        if candidate > gap:
            gap = candidate
            pair = [block[values.index(v)] for v in (lo, hi)]
            a, b = pair
            where = {
                "events": [rows[i]["trajectory_id"] for i, _ in pair],
                "time": rows[a[0]]["time"][a[1]],
                "values": [lo, hi],
                "samples": [a[1], b[1]],
                "target": name,
            }
    return {
        "max_abs_floor": float(gap / 2),
        "max_sd_floor": float(gap / (2 * Fraction(scale))) if scale else None,
        "nmse_floor": fsum(costs) / len(rows) / scale**2 if scale else None,
        "example": where,
    }


def bound(rows: list[dict], scale: dict, driver=None, *, current=False) -> dict:
    """Minimize over arbitrary deterministic maps of the specified information."""
    blocks = groups(rows, driver, current)
    per = {y: _target(rows, blocks, y, s) for y, s in scale.items()}
    normalized = all(scale.values())
    return {
        "max_sd_floor": max(v["max_sd_floor"] for v in per.values())
        if normalized
        else None,
        "nmse_floor": fsum(v["nmse_floor"] for v in per.values()) / len(per)
        if normalized
        else None,
        "per_target": per,
        "nontrivial_groups": len(blocks),
        "grouped_observations": sum(map(len, blocks)),
    }


def assess(rows: list[dict]) -> dict:
    _rows(rows, "train")
    scale = score._scales(rows)
    return {
        "scale": scale,
        "available": bound(rows, scale),
        "inputs": {
            u: {
                "current": bound(rows, scale, u, current=True),
                "omitted": bound(rows, scale, u),
            }
            for u in sorted(rows[0]["inputs"])
        },
    }


def _sheet(root: Path, data: dict) -> None:
    rows = []
    for label, p in data.items():
        for k, v in p["inputs"].items():
            a, b, d = p["available"], v["current"], v["omitted"]
            rows.append(
                [
                    label,
                    k,
                    a["max_sd_floor"],
                    b["max_sd_floor"],
                    d["max_sd_floor"],
                    a["nmse_floor"],
                    b["nmse_floor"],
                    d["nmse_floor"],
                ]
            )
    sheets.write(
        root / "FLOORS.csv",
        "variant input full_max_sd current_max_sd omitted_max_sd"
        " full_nmse current_nmse omitted_nmse",
        rows,
    )


def run(root: Path, packets: list[Path]) -> dict:
    """Numerical displays use floats. Use the exact paired test at boundaries."""
    plan = cohort.manifest(root, packets)
    with _lock(root):
        pin = locks.pin(
            root,
            plan,
            {
                "implementation": content_hash(Path(__file__).read_text()),
                "variance": content_hash(Path(score.__file__).read_text()),
                "packet": content_hash(Path(release.__file__).read_text()),
            },
        )
        data = {}
        for packet in sorted(packets):
            text, rows = release.packet(packet)
            key = plan[packet.name]["public"]
            if key != content_hash([text, rows]):
                raise ValueError("Changed input")
            data[packet.name] = locks.stage(root, key, pin, lambda r=rows: assess(r))
        if cohort.manifest(root, packets) != plan:
            raise ValueError("Public inputs changed")
        saved = sealed_write(
            root / "floors.json", {"plan": pin, "training_only": True, "limits": data}
        )
        _sheet(root, data)
        return saved


def main(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("packets", type=Path, nargs="+")
    a = p.parse_args(args)
    print(run(a.root, a.packets)["artifact_sha256"])


if __name__ == "__main__":
    main()
