"""Continue both CSTR-hard temperature revisions on the sealed training panels."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, _runtime, _source_identity
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import (
    memory_intake,
    memory_symmetry,
)
from autoformalism.research import (
    memory_recovery as study,
)
from autoformalism.staged_topology import content_hash
from scripts import candidate_revisions
from scripts.run_public_cstr_discovery import checkpoint

LABELS = ("cstr-hard-00", "cstr-hard-01")


def _plan(source: Path, revisions: Path) -> dict:
    return {
        "protocol": study.PROTOCOL,
        "training_only": True,
        "source": _source_identity(),
        "runtime": _runtime(),
        "scripts": content_hash(
            [Path(p).read_text() for p in (__file__, candidate_revisions.__file__)]
        ),
        "steps": study.STEPS,
        "budget_per_start": {
            "pooled": study.BUDGET,
            "profile": study.BUDGET,
            "protected": study.BUDGET,
            "points_only": study.POINT_BUDGET,
        },
        "inputs": {
            k: memory_intake.load(source, revisions, k)["identity"] for k in LABELS
        },
    }


def _row(record: dict) -> dict:
    item = {
        "calls": record["calls"],
        "check": record["check"],
        "stops": [a["stop"] for a in record["attempts"]],
        "selected": record["selected"],
    }
    if item["selected"] is None:
        return item
    a = study.selected(record)
    return item | {
        "nmse": a["training_nmse"],
        "point_mse": a["point_mse"],
        "points": a["points"],
        "lost": a["lost"],
        "grid_gap": a["report"]["grid_gap"],
        "sensitivity": record["information"]["status"],
    }


def _one(job) -> dict:
    root, source, revisions, label, arm, plan = job
    key = label + "-" + arm
    data = memory_intake.load(source, revisions, label)
    if data["identity"] != plan["inputs"][label]:
        raise ValueError("Changed intake")
    pin = content_hash([key, plan["artifact_sha256"]])

    def save(name, upstream, compute):
        print(key, name, flush=True)
        return checkpoint(
            root / "attempts", key + "-" + name, content_hash([pin, upstream]), compute
        )

    result = checkpoint(root, key, pin, lambda: study.run(data, arm, save))
    e = study.engine(data, arm)
    for stage in result["stages"].values():
        if stage["selected"] is not None:
            pick = study.selected(stage)
            fresh = study.replay(e, pick["parameters"], data["points"])
            if any(pick[k] != v for k, v in fresh.items()):
                raise ValueError(f"Changed training replay for {key}")
    parent = result["parent"]
    print(key, result["decision"], flush=True)
    return {
        "label": label,
        "arm": arm,
        "artifact": sealed_read(root / f"{key}.json")["artifact_sha256"],
        "parent": {
            "nmse": parent["training_nmse"],
            "points": parent["points"],
            "point_mse": parent["point_mse"],
        },
        "embedding": result["embedding"],
        "bound": memory_symmetry.bound(data),
        "stages": {name: _row(g) for name, g in result["stages"].items()},
        "decision": result["decision"],
    }


def run(root: Path, source: Path, revisions: Path, workers: int) -> dict:
    """Keep all new artifacts separate. Refuse changed inputs on resume."""
    if workers < 1 or any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, revisions)
    ):
        raise ValueError("Expected separate output and positive worker count")
    with _lock(root):
        identity = _plan(source, revisions)
        plan = sealed_write(root / "plan.json", identity)
        jobs = [
            (root, source, revisions, k, a, plan)
            for k in LABELS
            for a in ("control", "child")
        ]
        if workers == 1:
            rows = list(map(_one, jobs))
        else:
            with ProcessPoolExecutor(min(len(jobs), workers)) as pool:
                rows = list(pool.map(_one, jobs))
        if _plan(source, revisions) != identity:
            raise ValueError("Changed source or training inputs")
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "training_only": True, "rows": rows},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "revisions", "root"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    report = run(**vars(parser.parse_args()))
    print(
        json.dumps(
            {"rows": len(report["rows"]), "summary_sha256": report["artifact_sha256"]}
        )
    )
