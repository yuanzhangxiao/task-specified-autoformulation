"""Compare sealed forecasts for dependency-preserving and edge-adding edits."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release
from scripts.orion_feedback import data
from scripts.orion_grouped import cold

from . import evaluate, partition, predict


def describe(packet, fit, restricted, external):
    receipt, conf, models = partition.locked(restricted, fit, packet)
    req = predict.requests(conf, release.packet(packet)[1], external)
    schema = {
        "training": receipt["artifact_sha256"],
        "requests": content_hash(req),
        "mode": conf["mode"] if external is None else "external",
    }
    graphs = {k: {a: md[a] for a in partition.ARMS} for k, md in models.items()}
    return schema, graphs, req


def identity():
    return {
        "partition": partition.identity(),
        "prediction": predict.identity(),
        "score": content_hash(Path(evaluate.__file__).read_text()),
        "procedure": content_hash(Path(__file__).read_text()),
    }


def issue(
    root: Path,
    packet: Path,
    fit: Path,
    restricted: Path,
    workers: int,
    external: list | None,
):
    cold.separate(root, [packet, fit, restricted])
    schema, models, req = describe(packet, fit, restricted, external)
    with _lock(root):
        code = identity()
        pin = locks.pin(root, schema, code)
        jobs = predict._tasks(root, pin, models, req)
        digests = predict.train.execute(predict.run_one, jobs, workers)
        if code != identity():
            raise ValueError("Changed prediction procedure")
        return sealed_write(
            root / "issued.json", predict._materialize(schema, jobs, pin, digests)
        )


def assess(truth, requests, models, curves):
    panels = {}
    if set(curves) != set(requests):
        raise ValueError("Unknown forecast assignments")
    for part, batch in curves.items():
        group = part.split("-", 1)[0]
        table = panels.setdefault(group, {})
        for k, row in batch.items():
            if (
                k in table
                or k not in truth
                or inputs(truth[k]) != requests[part][k]
                or set(row) != set(partition.ARMS)
            ):
                raise ValueError("Mismatched restricted predictions")
            table[k] = {}
            for a, s in row.items():
                g = models[part][a]
                y = data.event(truth[k], g["input"], g["target"], training=True).y
                table[k][a] = evaluate.one(s, y, g["scales"]["output"])
    if not panels or any(set(tab) != set(truth) for tab in panels.values()):
        raise ValueError("Missing restricted predictions")
    return {
        k: {
            "details": table,
            "means": {
                a: fmean(v[a]["nmse"] for v in table.values())
                if all(
                    "failure" not in v[a] and not v[a]["review"] for v in table.values()
                )
                else None
                for a in partition.ARMS
            },
        }
        for k, table in panels.items()
    }


def score(
    root: Path,
    packet: Path,
    fit: Path,
    restricted: Path,
    external: list | None,
    answers: Path | None,
):
    schema, models, req = describe(packet, fit, restricted, external)
    pin = cold.check_plan(root, schema, identity())
    receipt = sealed_read(root / "issued.json")
    jobs = predict._tasks(root, pin, models, req)
    if receipt != dict(
        predict._materialize(schema, jobs, pin),
        artifact_sha256=receipt["artifact_sha256"],
    ):
        raise ValueError("Unconfirmed issue")
    if answers is None and external is None:
        rows = {v["trajectory_id"]: v for v in release.packet(packet)[1]}
    elif answers is not None and external is not None:
        rows = {f"request-{i}": v for i, v in enumerate(release.read_json(answers))}
    else:
        raise ValueError("Require paired control observations")
    result = assess(rows, req, models, receipt["curves"])
    return sealed_write(
        root / "scores.json",
        {
            "issued": receipt["artifact_sha256"],
            "observations": content_hash(rows),
            "panels": result,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["issue", "score"])
    p.add_argument("packet", type=Path)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--restricted", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--external", type=Path)
    p.add_argument("--outcomes", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    ext = release.read_json(a.external) if a.external else None
    args = a.root, a.packet, a.fit, a.restricted
    if a.action == "issue":
        if a.outcomes:
            raise ValueError("Do not supply outcomes to prediction")
        print(issue(*args, a.workers, ext)["artifact_sha256"])
    else:
        report = score(*args, ext, a.outcomes)
        print(a.root, {k: v["means"] for k, v in report["panels"].items()})


if __name__ == "__main__":
    main()
