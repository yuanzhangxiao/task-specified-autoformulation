"""Run or verify public discovery stages. Only content-bound inputs reach a worker."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import fit, inputs
from scripts.verification_feedback import revise

from . import prepare


def location(dest: Path, mode: str, key: str) -> Path:
    return dest / "cases" / mode / key


def work(task: tuple) -> tuple:
    packet, request, dest, identity, verify, first = task
    if inputs.fingerprint(packet, request) != identity:
        raise ValueError("Public inputs changed")
    if first:
        problem = inputs.load(packet, request)
        result = fit.start(problem, packet, request, dest / "initial", verify=verify)
    else:
        from scripts.model_discovery import pipeline

        result = pipeline.run(packet, request, dest, controls=True, verify=verify)
    print(dest.parent.name, packet.name, result[ids.DIGEST], flush=True)
    return dest.parent.name, packet.name, result[ids.DIGEST]


def run(
    public: Path,
    pin: str,
    dest: Path,
    workers: int,
    *,
    first: bool = False,
    verify: bool = False,
) -> str:
    roster = prepare.roster(public, pin)
    jobs = [
        (
            *prepare.paths(public, k, mode),
            location(dest, mode, k),
            entry["conditions"][mode],
            verify,
            first,
        )
        for k, entry in sorted(roster.items())
        for mode in prepare.CONDITIONS
    ]
    if dest.resolve().is_relative_to(public.resolve()) or workers < 1:
        raise ValueError("Separate outputs and a positive worker count required")
    with _lock(dest):
        data = {m: {} for m in prepare.CONDITIONS}
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for mode, task, seal in executor.map(
                work, reversed(jobs) if verify else jobs
            ):
                data[mode][task] = seal
        if prepare.roster(public, pin) != roster:
            raise ValueError("Study enrollment changed")
        return revise.record(
            dest,
            "initial" if first else "lock",
            {"manifest": pin, "cases": data, "coordinator": ids.sha(Path(__file__))},
            verify,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("public", type=Path)
    cli.add_argument("pin")
    cli.add_argument("dest", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--first", action="store_true", help="Only populate the first pool"
    )
    cli.add_argument("--verify", action="store_true")
    print(run(**vars(cli.parse_args())))
