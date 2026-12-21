"""Request, refit or keep a frozen parent using only training forecasts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score
from scripts.graph_release import locks

from . import assemble, choice, diagnose, flow, kernels, probes, typed


def identity():
    components = (choice, diagnose, flow, kernels, probes, typed, score, locks)
    return {
        "assembly": assemble.identity(),
        "components": {
            m.__name__: content_hash(Path(m.__file__).read_text()) for m in components
        },
        "driver": content_hash(Path(__file__).read_text()),
    }


def screen(folder, key, law, rows, reference):
    """Resume at a specific perturbation, then record a single decision."""

    def cache(n, i, fn):
        return locks.stage(folder, f"port-{n}-{i}", key, fn)

    def run():
        return diagnose.assessment(law, rows, reference, cache)

    with _lock(folder):
        report = locks.stage(folder, "report", key, run)
        digest = sealed_read(folder / "report.json")["artifact_sha256"]
    return {
        "digest": digest,
        "events": len(rows),
        "outputs": law.targets,
        "action": report["action"],
        "locations": report.get("locations", []),
        "reason": report.get("reason"),
    }


def _one(job):
    root, source, public, name, ref, pin = job
    record, rows, expected = assemble.load(source, public, name, ref)
    if len(rows) != ref["count"] or len(expected) != len(rows):
        raise ValueError("Expected one forecast per training event")
    law = kernels.load(record, [inputs(r) for r in rows])
    key = content_hash([pin, name, ref])
    result = screen(root / ref["public"], key, law, rows, expected)
    print(name, result["action"], result["locations"], result["reason"], flush=True)
    return name, {**result, "public": ref["public"], "method": record["method"]}


def run(root: Path, source: Path, public: Path, workers: int = 1):
    """Pin code and parent identity across restarts and process counts."""
    archive = assemble.index(source)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"parents": archive["artifact_sha256"]}, code)
        jobs = [
            (root, source, public, name, ref, pin)
            for name, ref in archive["tasks"].items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            reports = dict(pool.map(_one, jobs))
        if code != identity() or archive != assemble.index(source):
            raise ValueError("Parent or implementation changed during assessment")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": reports})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "source", "public"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.source, args.public, args.workers)["artifact_sha256"])
