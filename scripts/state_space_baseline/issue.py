"""Forecast the requests of a study with the sealed fits of a finished run.

    python -m scripts.state_space_baseline.issue models --packets PACKETS --run RUN \
        --output MODELS.csv
    python -m scripts.state_space_baseline.issue forecast --run RUN --handout HANDOUT \
        --output SUBMISSIONS

Nothing is fitted and nothing is chosen here. For every packet the run has already
issued one fit on all 16 training events, and that fit forecasts the new requests.
``models`` writes the list of these fits with their digests. The list of the registered
run is ``configs/phase_c_expansion_state_space_models.csv``. ``forecast`` stops if a fit
of the run is not the one on the list. It reads the handout only: packets, starts,
clocks and commanded inputs. It writes one submission file per packet for the
state-space model, the linear model and persistence.

The model knows time only as a share of the training run. Requests on another clock are
therefore refused. An event whose rollout diverges or never reaches the required
accuracy is reported as failed. No other model replaces it.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.benchmarks.expansion import folds, release
from autoformalism.benchmarks.expansion.submission import FORMAT, Contract, check
from scripts.state_space_baseline import run, sealed
from scripts.state_space_baseline.training import Events

METHODS = (*run.ARMS, "persistence")


def _events(request: dict, contract: Contract, fitted: Events) -> Events:
    """The requested events. Outputs hold the declared start and nothing else."""
    schedules = {r["slot"]: r["schedule"] for r in request["batch"]}
    names, asked = tuple(schedules), tuple(contract.domains.items())
    inputs = sorted(schedules[names[0]]["inputs"])
    if asked != tuple(zip(fitted.channels, fitted.domains, strict=True)):
        raise ValueError("the requests ask for other outputs than the model has")
    if any(not np.array_equal(contract.clocks[n], fitted.time) for n in names):
        raise ValueError("the requests have another clock than the training runs")
    start = np.array(
        [[contract.starts[n][k] for k in fitted.channels] for n in names], float
    )
    return Events(
        names,
        fitted.time,
        np.array([[schedules[n]["inputs"][k] for k in inputs] for n in names], float),
        np.repeat(start[:, :, None], len(fitted.time), axis=2),
        fitted.channels,
        fitted.domains,
    )


def forecast(
    handout: Path,
    out: Path,
    output: Path,
    halves: Path = folds.REGISTERED,
    models: Path = sealed.MODELS,
) -> list[dict]:
    """Write the submissions of all three methods; return their coverage."""
    done, rows = sealed.Run(handout / "packets", out, halves), []
    if other := sealed.exchanged(done, models):
        raise ValueError(f"{models.name} lists another fit of {other}")
    requests = sorted((handout / "requests").glob("*.json"))
    if lost := done.halves.keys() - {p.stem for p in requests}:
        raise ValueError(f"the handout holds no request for {', '.join(sorted(lost))}")
    for path in requests:
        packet, request = path.stem, read_seal(path)
        task = release.read_learner(handout / "packets" / packet).task
        contract = Contract.from_request(request, task)
        events = _events(request, contract, done.events(packet)[0])
        for method in METHODS:
            if method == "persistence":
                submitted = run._persistence(events)
            elif (fit := done.issued(packet, sealed.EVERY, method)[1]) is None:
                submitted = {n: {"failed": "no final fit"} for n in events.names}
            else:
                submitted, _ = run.forecast(run._restore(fit, done.settings), events)
            document = {
                "format": FORMAT,
                "packet": packet,
                "method": method,
                "events": submitted,
            }
            text = json.dumps(document) + "\n"
            release.publish(output / method / f"{packet}.json", text)
            found = check(contract, submitted).coverage()
            rows.append({"packet": packet, "method": method} | found)
    return rows


def _csv(path: Path, rows: list[dict]) -> None:
    """Write a list once. Another list at the same place is refused."""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    release.publish(path, stream.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("models", help="list the sealed fits and their digests")
    one.add_argument("--packets", required=True, type=Path)
    two = commands.add_parser("forecast", help="write submissions for a handout")
    two.add_argument("--handout", required=True, type=Path)
    for command in (one, two):
        command.add_argument("--run", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "models":
        rows = sealed.models(sealed.Run(args.packets, args.run))
        same = rows == sealed.published()  # before anything is written
        _csv(args.output, rows)
        print(f"{args.output}: {'the same as' if same else 'NOT'} the committed list")
        return
    for row in forecast(args.handout, args.run, args.output):
        print(f"{row['packet']} {row['method']}: {row['valid']} of {row['requested']}")


if __name__ == "__main__":
    main()
