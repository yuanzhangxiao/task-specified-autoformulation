"""Score sealed whole-event forecasts. This module is never imported by fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import release
from scripts.orion_feedback import data

from . import predict, search

ORDER = ("parent", *search.ARMS)


def one(curve: dict, y: np.ndarray, scale: float) -> dict:
    """Exclude the imposed first value. No averaging away failed rollouts."""
    if "failure" in curve:
        return {"failure": curve["failure"]}
    pred = np.asarray(curve["predicted"], dtype=float)
    if (
        pred.shape != y.shape
        or len(y) < 2
        or pred[0] != y[0]
        or not np.isfinite(pred).all()
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Invalid forecast, start or scale")
    e = (pred[1:] - y[1:]) / scale
    return {
        "nmse": float(np.mean(e**2)),
        "max_abs_sd": float(np.max(abs(e))),
        "gap": curve["gap"],
        "review": curve["review"],
    }


def summarize(records: dict) -> dict:
    n = len(records)
    if not n or any(set(row) != set(ORDER) for row in records.values()):
        raise ValueError("Missing paired comparisons")
    result = {}
    for arm in ORDER:
        clean = [row[arm] for row in records.values() if "failure" not in row[arm]]
        result[arm] = {
            "n": n,
            "failed": n - len(clean),
            "review": sum(v["review"] for v in clean),
            "nmse": float(np.mean([v["nmse"] for v in clean]))
            if len(clean) == n
            else None,
            "largest_gap": max((v["gap"] for v in clean), default=None),
            "worst": max((v["nmse"] for v in clean), default=None),
        }
    return result


def assess(md: dict, req: dict, issued: dict, truth: dict) -> dict:
    """Validate observations against the exact issued requests before pairing."""
    if set(issued) != set(md) or set(issued) != set(req):
        raise ValueError("Not all fits were issued")
    panels = {}
    for part, leaves in issued.items():
        name = part.split("-", 1)[0]
        if set(leaves) != set(req[part]):
            raise ValueError("Forecast panel changed")
        summary = panels.setdefault(name, {})
        for k, row in leaves.items():
            if k in summary or k not in truth or inputs(truth[k]) != req[part][k]:
                raise ValueError("Unmatched or duplicate observation")
            summary[k] = {}
            for arm, curve in row.items():
                g = md[part][arm]
                y = data.event(truth[k], g["input"], g["target"], training=True).y
                summary[k][arm] = one(curve, y, g["scales"]["output"])
    if not panels or any(set(batch) != set(truth) for batch in panels.values()):
        raise ValueError("Unbalanced event sets")
    return {k: {"records": v, "summary": summarize(v)} for k, v in panels.items()}


def score(
    root: Path,
    parent: Path,
    packet: Path,
    external: list | None = None,
    outcomes: Path | None = None,
) -> dict:
    """Read a complete prediction receipt before touching external control answers."""
    receipt, md, req = predict.locked(root, parent, packet, external)
    if external is None and outcomes is None:
        truth = {e["trajectory_id"]: e for e in release.packet(packet)[1]}
    elif external is not None and outcomes is not None:
        supplied = release.read_json(outcomes)
        if not isinstance(supplied, list):
            raise ValueError("Expected control rows")
        truth = {f"request-{i}": v for i, v in enumerate(supplied)}
    else:
        raise ValueError("External schedules and observation files must be paired")
    report = assess(md, req, receipt["curves"], truth)
    return sealed_write(
        root / "scores.json",
        {
            "issued": receipt["artifact_sha256"],
            "mode": receipt["mode"],
            "outcomes": content_hash(truth),
            "scorer": content_hash(Path(__file__).read_text()),
            "panels": report,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--outcomes", type=Path)
    a = p.parse_args()
    ext = release.read_json(a.external) if a.external else None
    result = score(a.root, a.fit, a.packet, ext, a.outcomes)
    for part, panel in result["panels"].items():
        print(
            a.root.name,
            part,
            {
                arm: (v["nmse"], v["failed"], v["review"])
                for arm, v in panel["summary"].items()
            },
        )


if __name__ == "__main__":
    main()
