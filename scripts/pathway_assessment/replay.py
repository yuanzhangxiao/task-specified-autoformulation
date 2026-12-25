"""Training-only replay of the selected graphs on isolated crossings."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import norm

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from scripts.formal_evaluation import freeze
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export
from scripts.phase_c_run import realize

from .crossing import Crossing, bounded
from .public import PublicCase, public_code, read_case


def score(
    case: PublicCase, record: dict, items: tuple[Crossing, ...], *, alpha: float
) -> dict:
    """Report possible pathways and realized differences independently."""
    if not items:
        return {"comparisons": []}
    if not 0 < alpha < 1:
        raise ValueError("Invalid error budget")
    realize.graph(record)
    encoded = {v: k for k, v in case.names.items()}
    requested = {x for w in items for x in w.pair}
    design = {
        r["trajectory_id"]: inputs(r)
        for r in case.rows
        if r["trajectory_id"] in requested
    }
    if set(design) != requested:
        raise ValueError("Unknown training event")
    requests = [
        {
            k: {encoded[x]: v for x, v in values.items()}
            if isinstance(values, dict)
            else values
            for k, values in row.items()
        }
        for row in design.values()
    ]
    answers = dict(zip(design, realize.predict(record, requests), strict=True))
    count = sum(len(r["time"]) - 1 for r in case.rows) * len(case.task.names("targets"))
    multiplier = norm.isf(alpha / (2 * count))
    available = {
        (case.names.get(a, a), case.names.get(b, b), kind)
        for a, b, kind in case.graph["possible"]
    }
    results = []
    for w in items:
        left, right = w.pair
        y = encoded[w.target]
        clock = design[left]["time"]
        a, b = (clock.index(t) for t in w.interval)
        diff = np.subtract(answers[left][y], answers[right][y])
        if len(diff) != len(clock) or not np.isfinite(diff).all():
            raise ArithmeticError("Invalid registered predictions")
        selected = [float(diff[clock.index(t)]) for t in w.times]
        tail = diff[a : b + 1]
        results.append(
            w.report()
            | {
                "path_in_graph": bool(w.clause & available),
                "predicted_at_observed_extrema": selected,
                "predicted_range": [float(tail.min()), float(tail.max())],
                "predicted_strict_reversal": bool(tail.min() < 0 < tail.max()),
                "sigma_below_for_simultaneous_band": float(w.radius / multiplier),
            }
        )
    return {
        "model": case.graph["model"],
        "n_measurements": count,
        "gaussian_multiplier": float(multiplier),
        "comparisons": results,
    }


def run(compiled: Path, method: Path, pin: str, root: Path) -> dict:
    version = freeze.load(method, pin)
    local = (
        "pathway_assessment/__init__",
        "pathway_assessment/public",
        "pathway_assessment/replay",
        "pathway_assessment/crossing",
        "graph_release/contrasts",
        "phase_c_run/realize",
    )
    alpha = 0.025
    with _lock(root), ZipFile(method / "MODELS.zip") as archive:
        seal = locks.pin(
            root,
            {"method": pin, "alpha": alpha, "name": "crossing_replay_v1"},
            public_code(local),
        )
        records = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            case = read_case(compiled, k, item, archive)
            margins = bounded(case.rows, dict.fromkeys(case.task.names("targets"), 0.0))
            items = tuple(w for w in margins if len(w.clause) == 1)
            if not items:
                records[k] = {"comparisons": []}
                continue
            ref = item["binding"]["public"]
            path = f"{ref}/base/models/{case.graph['method']}.json"
            model = ids.check(json.loads(archive.read(path)), case.graph["model"])
            records[k] = locks.stage(
                root,
                f"replay_{i:04d}",
                seal,
                partial(score, case, model, items, alpha=alpha),
            )
        digest = export(root / "results.json", {"plan": seal, "tasks": records})
        return {"plan": seal, "digest": digest, "considered": len(records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("pin")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
