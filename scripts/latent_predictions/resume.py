"""Continue a timed-out direct-answer batch without replaying completed answers."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json
from scripts.latent_hybrid import continue_batch, worker

from . import direct, direct_worker, pair_worker


def copy(plan: dict, source: Path, destination: Path, job: str, state: str) -> dict:
    """Require the exact registered requests and an interrupted prefix."""
    if read_json(source / "plan.json") != plan or plan["mode"] != "direct":
        raise ValueError("Wrong prompt batch")
    for name, module in (
        ("worker", worker),
        ("adapter", pair_worker),
        ("direct", direct_worker),
    ):
        script = Path(module.__file__)
        original = source / script.name
        if (
            original.is_symlink()
            or ids.sha(original) != plan[name]
            or ids.sha(script) != plan[name]
        ):
            raise ValueError("Wrong request adapter")
    previous = worker.requests
    try:
        direct_worker.attach(worker, pair_worker)
        return continue_batch.copy(source, destination, job, state, stage=direct.build)
    finally:
        worker.requests = previous


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("design")
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("job")
    cli.add_argument("state")
    a = cli.parse_args()
    expected = direct.joined(a.folder, a.design)
    print(copy(expected, a.source, a.destination, a.job, a.state))
