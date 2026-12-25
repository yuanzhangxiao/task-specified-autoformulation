"""Verify the recorded conditional experiment and compute regularity curves."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.formal_task import Removal
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export, read

from . import conditional, regularity, verify
from .public import public_code, read_case


def curves(panel: conditional.Panel) -> dict:
    """Entire-panel descriptive sensitivity, separate from the omitted events."""
    laws = conditional.fit(panel)
    x = np.column_stack([v[:, 1:].ravel() for v in panel.signals.values()])
    y = panel.response[:, 1:].ravel()
    features = {"current": x}
    for key, law in laws.items():
        if law.tau:
            z = verify.propagated(
                panel.times, panel.signals[law.driver], law.tau, law.initial
            )
            features[key] = np.column_stack([x, z.ravel()])
    levels = (0.25, 1.0, 2.0, 5.0, 10.0, 100.0)
    results = {}
    for key, points in features.items():
        _, ids = np.unique(points, axis=0, return_inverse=True)
        lower, upper = np.full(ids.max() + 1, np.inf), np.full(ids.max() + 1, -np.inf)
        np.minimum.at(lower, ids, y)
        np.maximum.at(upper, ids, y)
        results[key] = {
            "law": asdict(laws[key]),
            "refined": asdict(verify.refine(panel, laws[key])),
            "distinct": len(lower),
            "unrestricted_error": float(np.max(upper - lower) / 2),
            "profile": regularity.standardized(points, y, levels),
            "required": regularity.minimum_slopes(points, y, (0.0, 0.01, 0.1)),
        }
    return results


def run(
    compiled: Path, method: Path, pin: str, source: Path, digest: str, root: Path
) -> dict:
    version = freeze.load(method, pin)
    receipt = read(source / "results.json", digest)
    if sealed_read(source / "plan.json")["config"]["method"] != pin:
        raise ValueError("Wrong training source")
    local = (
        "pathway_assessment/__init__",
        "pathway_assessment/public",
        "pathway_assessment/conditional",
        "pathway_assessment/regularity",
        "pathway_assessment/verify",
        "pathway_assessment/checks",
        "protected_rehearsal/nominate",
    )
    with _lock(root), ZipFile(method / "MODELS.zip") as archive:
        seal = locks.pin(root, {"source": digest, "method": pin}, public_code(local))
        cases = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            case = read_case(compiled, k, item, archive)
            for j, m in enumerate(case.task.mechanisms):
                if not isinstance(m, Removal) or not m.measured_rate:
                    continue
                name = f"{k}/{j + 1}"
                previous = receipt["cases"][name]
                p = case.panel(m)
                events = []
                for r, (row, original) in enumerate(
                    zip(case.rows, previous["events"], strict=True)
                ):
                    filename = original["details"]
                    if (
                        Path(filename).name != filename
                        or original["omitted"] != row["trajectory_id"]
                    ):
                        raise ValueError("Unexpected omission")
                    leaf = sealed_read(source / filename)
                    data = leaf["value"]
                    measured = {
                        a: {"law": v["law"], "mse": v["mse"]} for a, v in data.items()
                    }
                    if (
                        leaf["plan"] != receipt["plan"]
                        or measured != original["selected"]
                    ):
                        raise ValueError("Altered fold")
                    events.append(
                        locks.stage(
                            root,
                            f"check_{i}_{j}_{r}",
                            seal,
                            partial(verify.verify_omission, p, r, data),
                        )
                    )
                cases[name] = {
                    "verification": events,
                    "sensitivity": locks.stage(
                        root, f"curves_{i}_{j}", seal, partial(curves, p)
                    ),
                }
        checksum = export(root / "results.json", {"plan": seal, "cases": cases})
        return {"plan": seal, "digest": checksum, "cases": len(cases)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("pin")
    parser.add_argument("source", type=Path)
    parser.add_argument("digest")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(**vars(args)), indent=2))
