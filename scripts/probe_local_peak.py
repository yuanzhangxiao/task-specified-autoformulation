"""Challenge an isolated training peak without changing the frozen equations."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import peak_recovery_probe as peaks
from autoformalism.research import revision_feasibility as solver
from autoformalism.staged_topology import content_hash
from scripts import run_stopping_revision as source
from scripts.run_public_cstr_discovery import checkpoint

ROOT = Path("output/orion-local-peak-20261213")
FROZEN = "87fcf2f974699c85e1269d211260a207c83dba6acbce62f1d5a5ec611f491357"
LIMIT = 1500
WEIGHTS = (0.0, 0.001, 0.01, 0.1)
STARTS = {"retained": None, "slower": 1 / 20}


def intake() -> dict:
    """Require the actual stopping receipts and the identical fitting subset."""
    runner = source.runner
    cohort, _, _ = runner.intake()
    plan = sealed_read(source.ROOT / "plan.json")
    frozen = sealed_read(source.ROOT / "frozen.json")
    if (
        plan["artifact_sha256"] != frozen["plan"]
        or plan["code"] != source.identity()
        or plan["inputs"] != {k: content_hash(v) for k, v in cohort.items()}
    ):
        raise ValueError("Different source fits")
    fits = runner.support._fits(source.ROOT, FROZEN)
    return {key: (inputs, fits[key]) for key, (inputs, _) in cohort.items()}


def localized(row: dict) -> dict:
    """Keep one reproducibly early dose for the extra residuals."""
    feedback = row["feedback"]
    if (
        not feedback["stable"]
        or feedback["eligible_for_peak_review"]
        or len(feedback["early_doses"]) != 1
    ):
        raise ValueError("Expected a single early dose in two stable fits")
    dose = feedback["early_doses"][0]
    first, second = [b["timing"] for b in row["branches"]]
    group = first["groups"][dose]
    other = second["groups"][dose]
    if not group["early"] or not other["early"] or group["events"] != other["events"]:
        raise ValueError("Peak branches disagree")
    return first | {"groups": {dose: group}}


def _trial(inputs, row, weight, start):
    engine = source.runner.search.prepare(
        *inputs, source.runner.search.SETTINGS["seed"]
    ).engine
    engine.set_resolution(row["fit"]["rk4_substeps"])
    objective = peaks.PeakObjective(engine, inputs[1], localized(row))
    objective.weights *= np.sqrt(weight / peaks.WEIGHT)
    model = solver.Projected(objective)
    x = engine.vector(row["fit"]["parameters"])
    if STARTS[start] is not None:
        x = model.rate.change(x, STARTS[start])
    return model.solve(x, "ratio", LIMIT)


def _job(args):
    root, digest, name, case, weight, start = args
    if (root / "search.json").exists() and not (
        root / "runs" / f"{name}.json"
    ).is_file():
        raise ValueError("Missing sealed trial")
    shot = checkpoint(
        root / "runs",
        name,
        content_hash([digest, name]),
        partial(_trial, *case, weight, start),
    )
    print(name, shot["calls"], shot["stop"], flush=True)
    return name, content_hash(shot)


def identity():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(peaks.__file__), Path(solver.__file__))
    } | source.identity()


def run(root: Path, workers: int) -> dict:
    if not 1 <= workers <= 8:
        raise ValueError("Expected 1 to 8 workers")
    with _lock(root):
        cases = intake()
        plan = sealed_write(
            root / "plan.json",
            {
                "source": FROZEN,
                "code": identity(),
                "weights": list(WEIGHTS),
                "starts": STARTS,
                "limit": LIMIT,
                "protocol": "local-peak-1",
            },
        )
        digest = plan["artifact_sha256"]
        tasks = [
            (root, digest, f"{key}-{start}-{weight}", case, weight, start)
            for start in STARTS
            for weight in WEIGHTS
            for key, case in cases.items()
        ]
        with ProcessPoolExecutor(workers) as pool:
            runs = dict(pool.map(_job, tasks))
        if plan["code"] != identity():
            raise ValueError("Changed probe")
        return sealed_write(root / "search.json", {"plan": digest, "runs": runs})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.root, args.workers)["artifact_sha256"])
