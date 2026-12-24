"""Custody stage. Separate training, command-only requests and scoring labels."""

from __future__ import annotations

import argparse
from itertools import chain
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.orion_constructed import design, mechanism

from . import records as rec
from .devices import ARCHIVES, physical
from .draws import synthetic


def prepare(root: Path) -> str:
    covered = rec.sources("prepare", "draws", "devices")
    entropy = int(rec.REG[:32], 16)
    training = {}
    labels = {}
    for row in chain(physical(root / "sources"), synthetic(entropy)):
        train = row.fitting
        train.split()
        seed = ids.content_hash([train.description, train.dt, train.full.x.tolist()])
        key = seed[:24]
        if key in training:
            raise ValueError("Duplicate system")

        def target(folder, key=key):
            return root / folder / (key + ".npz")

        p = rec.save(
            target("train"), x=train.full.x, y=train.full.y, groups=train.groups
        )
        future = rec.save(target("command"), x=row.future.x)
        outcome = rec.save(target("vault"), y=row.outcome)
        training[key] = {
            "training": p,
            "description": train.description,
            "dt": train.dt,
            "command": future,
            "cut": row.future.cut,
            "answers": outcome,
        }
        labels[key] = row.audit
    if len(training) != 56:
        raise ValueError("Incomplete transfer packet")
    vault = ids.write(root / "vault" / "key.json", {"labels": labels})[ids.DIGEST]
    book = {
        "plan": rec.REG,
        "module": covered,
        "raw": {s: x[0] for s, x in ARCHIVES.items()},
        "custody": vault,
        "generators": [ids.sha(Path(m.__file__)) for m in (design, mechanism)],
        "cases": dict(sorted(training.items())),
    }
    return ids.write(root / "design.json", book)[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    print(prepare(p.parse_args().root))
