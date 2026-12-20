"""Freeze prospective predictions at all policy endpoints and stopping rounds."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold

from . import pipeline, prefix, schedules, train


def identity():
    return {
        "pipeline": pipeline.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(schedules.__file__)]
        },
    }


def setup(packet: Path, fit: Path, design: Path):
    bank = sealed_read(design / "schedules.json")
    text, rows = release.packet(packet)
    if schedules.design(rows) != bank["schedules"]:
        raise ValueError("Changed prospective schedule design")
    tr, config, graphs = train.locked(fit, text, rows)
    if config["assign"] != {"full": []}:
        raise ValueError("New schedules require a fit on every event")
    options = prefix.proposals(fit / "full", graphs["full"], None)
    tags = {k: content_hash(v) for k, v in options.items()}
    if set(tags) != set(prefix.order()):
        raise ValueError("Unpaired prefixes")
    requests = {str(i): v["request"] for i, v in enumerate(bank["schedules"])}
    spec = {
        "schedules": bank["artifact_sha256"],
        "fit": tr["artifact_sha256"],
        "index": tags,
    }
    return spec, {tags[k]: v for k, v in options.items()}, requests


def issue(root: Path, packet: Path, fit: Path, design: Path, workers: int) -> dict:
    """Issue the entire panel before the simulator can generate any new observations."""
    cold.separate(root, [packet, fit, design])
    spec, models, requests = setup(packet, fit, design)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, spec, code)
        jobs = {k: (root / k, pin, g, requests) for k, g in models.items()}
        measurements = train.execute(prefix.batch, jobs, workers)
        if identity() != code:
            raise ValueError("Predictor changed")
        return sealed_write(root / "issued.json", {"plan": pin, "curves": measurements})


def locked(root: Path, packet: Path, fit: Path, design: Path):
    spec, models, requests = setup(packet, fit, design)
    pin = cold.check_plan(root, spec, identity())
    result = sealed_read(root / "issued.json")
    if result["plan"] != pin or set(result["curves"]) != set(models):
        raise ValueError("Unconfirmed forecast set")
    for key, d in result["curves"].items():
        if set(requests) != set(d):
            raise ValueError("Incomplete forecasts")
        for j, v in d.items():
            piece = sealed_read(root / key / (content_hash(j) + ".json"))
            if (
                piece["plan"] != content_hash([pin, models[key], requests[j]])
                or piece["value"] != v
            ):
                raise ValueError("Changed prospective predictions")
    return spec, result, requests


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet", type=Path)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(issue(a.root, a.packet, a.fit, a.design, a.workers)["artifact_sha256"])


if __name__ == "__main__":
    main()
