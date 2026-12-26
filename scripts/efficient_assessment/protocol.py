"""Public training experiments with content-addressed per-split checkpoints."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter, process_time

from autoformalism.fitting.public_fitting import _lock
from scripts.competing_hypotheses.public import packet
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment.public import public_code


def identity(files: tuple[str, ...], extra: tuple[str, ...] = ()) -> dict:
    shared = (
        "graph_release/causal_assess",
        "graph_release/topology",
        "pathway_assessment/specification",
        "pathway_assessment/public",
        *(
            "competing_hypotheses/" + k
            for k in (
                "__init__",
                "activity",
                "public",
                "selection",
                "routes",
                "numerics",
                "process",
                "generation",
                "lag",
                "grammar",
                "overlap",
            )
        ),
        *("efficient_assessment/" + k for k in ("__init__", "protocol", *files)),
        *extra,
    )
    return public_code(shared)


def cli(text: str) -> dict:
    p = argparse.ArgumentParser(description=text)
    p.add_argument("compiled", type=Path)
    p.add_argument("method", type=Path)
    p.add_argument("pin")
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    return vars(p.parse_args())


def clock() -> tuple[float, float]:
    return perf_counter(), process_time()


def elapsed(start: tuple[float, float]) -> dict:
    wall, cpu = clock()
    return {"wall": wall - start[0], "cpu": cpu - start[1]}


def public_study(
    compiled: Path,
    method: Path,
    pin: str,
    root: Path,
    *,
    smoke: bool,
    config: dict,
    code: dict,
    evaluate: Callable,
) -> dict:
    """Record timings separately so runtime jitter cannot change a result digest."""
    version = freeze.load(method, pin)
    settings = {**config, "method": pin, "smoke": smoke}
    with _lock(root):
        plan = locks.pin(root, settings, code)
        reports = {}
        for i, (k, item) in enumerate(sorted(version["tasks"].items())):
            task, rows = packet(compiled, k, item)
            halves = []
            for j in range(2):
                name = f"split_{i:03}_{j}"
                call = partial(
                    evaluate, task, rows, i, j, root / (name + ".timing.json")
                )
                data = locks.stage(root, name, plan, call)
                if data["index"] != [i, j]:
                    raise ValueError("Checkpoint index changed")
                halves.append(data)
            reports[k] = halves
            print(json.dumps({"task": i, "name": k, "plan": plan[:10]}), flush=True)
            if smoke:
                break
        record = {"plan": plan, "config": settings, "tasks": reports}
        digest = export(root / "results.json", record)
        return {"digest": digest, "plan": plan, "tasks": len(reports)}
