"""Training-only evidence for graph clauses, independent of numerical menus.

Report a radius of robustness for the recorded samples rather than assuming a
known noise level or treating a zero simulated noise flag as an error bound.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.formal_task import Task
from scripts.graph_release import contrasts, locks
from scripts.graph_release.topology import Fact
from scripts.ordered_assessment.storage import export, read
from scripts.pathway_assessment import crossing, specification

from . import protocol, transfer


def diagnostic(task: Task, rows: list[dict]) -> dict:
    """Use joint disjunctions. Never assign a difference to a single member."""
    if (
        task.initialization != "common_hidden_preparation"
        or task.interpolation != "piecewise_linear"
    ):
        raise ValueError("Unsupported preparation or interpolation")
    targets = task.names("targets")
    rules = specification.compile_task(task)
    scales = {s: float(np.std([r["targets"][s] for r in rows])) for s in targets}
    fixed = dict.fromkeys(targets, 0.0)
    observed = contrasts.bounded(rows, fixed)
    changes = crossing.bounded(rows, fixed) if len(targets) == 1 else ()
    evidence = (*observed, *changes)
    assessment = specification.implications(rules, evidence)

    def report(w):
        result = w.report()
        sd = scales[w.target]
        result["sd_radius"] = result["minimum_worst_error"] / sd if sd else None
        result["kind"] = (
            "order_reversal" if isinstance(w, crossing.Crossing) else "difference"
        )
        return result

    details = [report(w) for w in evidence]
    for x in assessment["components"].values():
        ids = x["graph_witnesses"]
        x["strongest_index"] = max(
            ids, key=lambda j: details[j]["sd_radius"] or 0.0, default=None
        )
    # Keep links from measured starts separate. A starting offset is not itself
    # a demonstrated ongoing or signed effect on the other output.
    held = [
        i
        for i, w in enumerate(evidence)
        if len(w.clause) == 1
        and any(
            Fact(x, w.target, "initial") in w.clause for x in targets if x != w.target
        )
    ]
    return {
        "events": len(rows),
        "scales": scales,
        "requirements": len(rules),
        "start_effects": held,
        "witnesses": details,
        "assessment": assessment,
    }


def panels(task: Task, rows: list[dict]) -> dict:
    """Apply exactly the same test to each half and to the full training set."""
    return {
        k: diagnostic(task, v)
        for k, v in (("A", rows[::2]), ("B", rows[1::2]), ("full", rows))
    }


def run(intake: Path, digest: str, root: Path) -> dict:
    manifest = read(intake / "intake.json", digest)
    config = {"name": "independent_witnesses_1", "public_sha256": digest}
    code = protocol.identity(
        ("transfer", "witnesses"),
        ("graph_release/contrasts", "pathway_assessment/crossing"),
    )
    with _lock(root):
        seal = locks.pin(root, config, code)
        results = {}
        for i, (key, item) in enumerate(sorted(manifest["packets"].items())):
            task, rows = transfer.packet(intake / "intake", key, item["files"])
            results[key] = locks.stage(
                root, f"assessment_{i:03}", seal, partial(panels, task, rows)
            )
        result = export(
            root / "results.json", {"plan": seal, "config": config, "tasks": results}
        )
        return {"digest": result, "plan": seal, "tasks": len(results)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("intake", type=Path)
    p.add_argument("digest")
    p.add_argument("root", type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
