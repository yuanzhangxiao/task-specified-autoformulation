"""Replay all measured, regulated loss hypotheses on training events alone."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.formal_task import Removal
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export

from . import conditional
from .public import PublicCase, public_code, read_case


def experiment(
    case: PublicCase, m: Removal, root: Path, prefix: str, seal: str
) -> dict:
    """One checkpoint per omitted event with all parameters and reconstructions."""
    info = {"source": m.source, "baseline": m.baseline, "measured": m.measured_rate}
    if not m.measured_rate:
        return info | {"status": "loss_unobserved"}
    p = case.panel(m)
    rate = case.series(m.measured_rate)
    variance = float(rate.var())
    if variance == 0:
        return info | {"status": "constant_rate"}
    results, events = [], []
    for j, row in enumerate(case.rows):
        leaf = f"{prefix}_omit_{j:04d}"
        result = locks.stage(root, leaf, seal, partial(conditional.fold, p, j))
        results.append(result)
        events.append(
            {
                "omitted": row["trajectory_id"],
                "details": leaf + ".json",
                "selected": {
                    k: {"law": v["law"], "mse": v["mse"]} for k, v in result.items()
                },
            }
        )
    mse = np.array([[r[k]["mse"] for k in conditional.ARMS] for r in results])
    return info | {
        "status": "conditional_only",
        "events": events,
        "rate_variance_including_starts": variance,
        "omitted_post_start_nmse": dict(
            zip(conditional.ARMS, (mse.mean(axis=0) / variance).tolist(), strict=True)
        ),
        "wins_against_current": int(np.sum(mse[:, 1] < mse[:, 0])),
        "wins_against_other_history": int(np.sum(mse[:, 1] < mse[:, 2])),
    }


def run(compiled: Path, method: Path, pin: str, root: Path) -> dict:
    """Use one registered training panel for every compatible task in the archive."""
    version = freeze.load(method, pin)
    sources = (
        "pathway_assessment/__init__",
        "pathway_assessment/public",
        "pathway_assessment/conditional",
        "pathway_assessment/reconstruction",
        "protected_rehearsal/nominate",
    )
    with _lock(root), ZipFile(method / "MODELS.zip") as archive:
        seal = locks.pin(
            root, {"method": pin, "name": "conditional_rate_v1"}, public_code(sources)
        )
        observations = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            case = read_case(compiled, k, item, archive)
            for j, m in enumerate(case.task.mechanisms):
                if isinstance(m, Removal):
                    key = f"{k}/{j + 1}"
                    observations[key] = experiment(case, m, root, f"case_{i}_{j}", seal)
        value = {
            "plan": seal,
            "considered": len(version["tasks"]),
            "cases": observations,
        }
        digest = export(root / "results.json", value)
        return {
            "digest": digest,
            "plan": seal,
            "considered": len(version["tasks"]),
            "assessments": len(observations),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("method", type=Path)
    parser.add_argument("pin")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.compiled, args.method, args.pin, args.output), indent=2))
