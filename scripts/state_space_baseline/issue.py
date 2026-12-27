"""Forecast the requests of a study with the sealed fits of a finished run.

    python -m scripts.state_space_baseline.issue models --run RUN --output MODELS.csv
    python -m scripts.state_space_baseline.issue forecast --run RUN --handout HANDOUT \
        --output SUBMISSIONS

Nothing is fitted and nothing is chosen here. For every packet the run has already
issued one fit on all 16 training events, and that fit forecasts the new requests.
``models`` lists the digests of these fits, so that they can be published before a study
is built. ``forecast`` reads the handout only: packets, starts, clocks and commanded
inputs. It writes one submission file per packet for the state-space model, the linear
model and persistence, and the list of models that it used.

An event whose rollout diverges or never reaches the required accuracy is reported as
failed. No other model replaces it.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import folds, release
from autoformalism.benchmarks.expansion.submission import FORMAT, Contract, check
from scripts.state_space_baseline import run
from scripts.state_space_baseline.diagnose import settings
from scripts.state_space_baseline.training import Events

METHODS = (*run.ARMS, "persistence")
EVERY = "all"  # the subset with all 16 training events


def _issued(out: Path, packet: str, arm: str) -> dict | None:
    """The job of the fit that the run used for its own forecasts of a packet."""
    return read_seal(out / "forecasts" / arm / EVERY / f"{packet}.json")["fit"]


def models(out: Path, halves: Path = folds.REGISTERED) -> list[dict]:
    """The fit on all training events of every packet, with the digest of its file."""
    rows = []
    for packet, half in run._halves(halves).items():
        for arm in run.ARMS:
            job = _issued(out, packet, arm)
            row = {"system": half["system"], "packet": packet, "method": arm}
            if job is None:
                rows.append(row | {"fit": "none", "latent": "", "sha256": ""})
                continue
            path = run.Job(**job).path
            digest = release.file_sha256(out / path)
            rows.append(row | {"fit": path, "latent": job["latent"], "sha256": digest})
    return rows


def _events(request: dict, contract: Contract) -> Events:
    """The requested events. Outputs hold the declared start and nothing else."""
    schedules = {r["slot"]: r["schedule"] for r in request["batch"]}
    names, channels = tuple(schedules), tuple(contract.domains)
    clock = contract.clocks[names[0]]
    if any(not np.array_equal(contract.clocks[n], clock) for n in names):
        raise ValueError("the requests have different clocks")
    inputs = sorted(schedules[names[0]]["inputs"])
    start = np.array([[contract.starts[n][k] for k in channels] for n in names], float)
    return Events(
        names,
        clock,
        np.array([[schedules[n]["inputs"][k] for k in inputs] for n in names], float),
        np.repeat(start[:, :, None], len(clock), axis=2),
        channels,
        tuple(contract.domains.values()),
    )


def forecast(handout: Path, out: Path, output: Path) -> list[dict]:
    """Write the submissions of all three methods; return their coverage."""
    fixed, rows = settings(out), []
    for path in sorted((handout / "requests").glob("*.json")):
        packet, request = path.stem, read_seal(path)
        task = release.read_learner(handout / "packets" / packet).task
        contract = Contract.from_request(request, task)
        events = _events(request, contract)
        for method in METHODS:
            if method == "persistence":
                submitted = run._persistence(events)
            elif (job := _issued(out, packet, method)) is None:
                submitted = {n: {"failed": "no final fit"} for n in events.names}
            else:
                fit = read_seal(out / run.Job(**job).path)
                submitted, _ = run.forecast(run._restore(fit, fixed), events)
            document = {"format": FORMAT, "packet": packet, "events": submitted}
            text = json.dumps(document) + "\n"
            release.publish(output / method / f"{packet}.json", text)
            found = check(contract, submitted).coverage()
            rows.append({"packet": packet, "method": method} | found)
    return rows


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("models", help="list the sealed fits and their digests")
    two = commands.add_parser("forecast", help="write submissions for a handout")
    two.add_argument("--handout", required=True, type=Path)
    for command in (one, two):
        command.add_argument("--run", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "models":
        _csv(args.output, models(args.run))
        print(f"{args.output}: publish it before the study is built")
        return
    for row in forecast(args.handout, args.run, args.output):
        print(f"{row['packet']} {row['method']}: {row['valid']} of {row['requested']}")


if __name__ == "__main__":
    main()
