"""Validate all archived training rollouts with the authors' public interface."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np


def check(root: Path, pin: str) -> str:
    """Require all events used for previously computed contrasts to be admissible."""
    from external import index
    from produce import guard

    guard()
    from autoformalism.benchmarks.expansion import release, submission

    from autoformalism.benchmarks.audited_release import read_seal, seal

    roster = index(root, "curves/roster.json", pin)
    rows = {}
    target = root / "domain_check"
    plan = {"roster": pin, "code": release.file_sha256(Path(__file__))}
    for key, meta in roster["packets"].items():
        folder = root / "packets" / key
        batch = release.training_data(release.read_learner(folder))
        if (
            batch.name != "train"
            or [e.trajectory_id for e in batch.rows] != meta["events"]
        ):
            raise ValueError("Unexpected replay order")
        task = read_seal(folder / "task.json")
        domains = {
            c["name"]: c.get("domain", "unspecified")
            for c in task["channels"]
            if c["role"] == "targets"
        }
        contract = submission.Contract(
            {e.trajectory_id: np.array(e.time) for e in batch.rows},
            {
                e.trajectory_id: {n: x[0] for n, x in e.targets.items()}
                for e in batch.rows
            },
            domains,
        )
        receipt = target / (key + ".json")
        observed = Counter()
        for slot, entry in meta["fits"].items():
            file = root / "curves" / entry["path"]
            if (
                file.parent != root / "curves" / key
                or file.is_symlink()
                or release.file_sha256(file) != entry["sha256"]
            ):
                raise ValueError("Changed trajectory")
            cube = np.load(file, allow_pickle=False)
            submitted = {
                name: {
                    "time": contract.clocks[name],
                    "targets": dict(zip(meta["targets"], matrix, strict=True)),
                }
                for name, matrix in zip(meta["events"], cube, strict=True)
            }
            result = submission.check(contract, submitted)
            for name, ev in result.events.items():
                observed[ev.status] += 1
                if not ev.valid:
                    raise ValueError(
                        f"Withhold contrast for {key}/{slot}/{name} due to {ev.issues}"
                    )
        if observed["valid"] != len(batch.rows) * len(meta["fits"]):
            raise ValueError("Missing validity judgment")
        seal(receipt, plan | {"totals": dict(observed)})
        rows[key] = [release.file_sha256(receipt), observed["valid"]]
    path = target / "index.json"
    seal(path, plan | {"packets": rows})
    print("Valid training replays", sum(v for _, v in rows.values()))
    return release.file_sha256(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    print("Validity", check(args.root, args.pin))
