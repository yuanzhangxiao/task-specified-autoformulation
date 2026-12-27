"""Separate evaluator. Run by filename in the pinned benchmark checkout after lock."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def index(root: Path, name: str, pin: str):
    from autoformalism.benchmarks.expansion.release import file_sha256

    from autoformalism.benchmarks.audited_release import read_seal

    if file_sha256(root / name) != pin:
        raise ValueError("Unrecognized training replay")
    return read_seal(root / name)


def replay(root: Path, folder: str, task: dict, design: dict) -> dict:
    """Use the authors' reader unmodified. Access only the public training rows."""
    from autoformalism.benchmarks.expansion import clauses, release
    from autoformalism.benchmarks.expansion.candidates import rendering
    from autoformalism.benchmarks.expansion.systems import SYSTEMS

    s = SYSTEMS[design["system"]]
    packet = release.read_learner(root / "packets" / folder)
    batch = release.training_data(packet)
    series = {v.trajectory_id: v for v in batch.rows}
    names = task["targets"]
    event_ids = task["events"]
    if (
        set(series) != set(event_ids)
        or len(series) != len(event_ids)
        or batch.name != "train"
        or not design["primary"]
    ):
        raise ValueError("Different training schedule")
    data = np.array([[series[event].targets[n] for n in names] for event in event_ids])
    alias = rendering(s, design["tier"], design["naming"])
    columns = {k: names.index(v) for k, v in alias.items() if v in names}
    rows = {k: event_ids.index(v) for k, v in release.opaque_ids(s).items()}
    sd = {k: float(data[:, j, :].std()) for k, j in columns.items()}

    def measurements(values):
        return clauses.readings(s, lambda key, n: values[rows[key], columns[n]], sd)

    truth = measurements(data)
    answers = {}
    for slot, spec in task["fits"].items():
        f = root / "curves" / spec["path"]
        if (
            f.parent != root / "curves" / folder
            or f.is_symlink()
            or release.file_sha256(f) != spec["sha256"]
        ):
            raise ValueError("Unknown curve")
        model = np.load(f, allow_pickle=False)
        if (
            model.shape != data.shape
            or not np.isfinite(model).all()
            or not np.array_equal(model[:, :, 0], data[:, :, 0])
        ):
            raise ValueError("Wrong starts or grids")
        diff = (model - data)[:, :, 1:] / np.std(data, axis=(0, 2))[None, :, None]
        if not np.isclose(np.mean(diff**2), spec["loss"], atol=1e-10, rtol=1e-8):
            raise ValueError("Changed score")
        results = clauses.compare(s, truth, measurements(model))
        statements = clauses.evidence(s, results)
        counts = clauses.tally(results, statements)
        answers[slot] = {
            "entries": [q | {"grade": clauses.behaviour(q)} for q in results],
            "counts": counts,
        }
    return {
        "models": answers,
        "contrasts": [
            {
                "key": c.key,
                "question": c.shows,
                "measure": c.measure,
                "target": alias[c.output],
                "active": event_ids[rows["train_" + c.event]],
                "control": event_ids[rows["train_" + c.control]],
            }
            for c in clauses.CONTRASTS[s.key]
        ],
    }


def assess(root: Path, digest: str) -> str:
    from produce import guard

    guard()
    from autoformalism.benchmarks.expansion.release import file_sha256

    from autoformalism.benchmarks.audited_release import seal

    records = index(root, "curves/roster.json", digest)
    design = index(root, "design.json", records["plan"]["design"])["packets"]
    tasks = {k: r for k, r in design.items() if r["primary"]}
    if tasks.keys() != records["packets"].keys():
        raise ValueError("Missing primary packet")
    folder = root / "external"
    method = {"roster": digest, "code": file_sha256(Path(__file__))}
    results = {}
    for token, item in records["packets"].items():
        packet = folder / (token + ".json")
        report = replay(root, token, item, tasks[token])
        seal(
            packet, method | {"report": json.loads(json.dumps(report, allow_nan=False))}
        )
        results[item["code"]] = [token, file_sha256(packet)]
        print(token, len(report["models"]), "checks", flush=True)
    path = folder / "index.json"
    seal(path, method | {"reports": results})
    return file_sha256(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("roster_digest")
    args = p.parse_args()
    print("Behavior", assess(args.root, args.roster_digest))
