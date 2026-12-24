"""Replicate D in reverse order, without task metadata or any language model."""

import argparse
from dataclasses import replace
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.graph_release.release import read_json

from . import fit, train
from . import records as r


def verify(root: Path, design: str):
    packet = r.release(root, design)
    engine = train.environment()
    proofs = {}
    for key, spec in sorted(packet["cases"].items(), reverse=True):
        path = root / "standalone" / (key + ".json")
        inputs = replace(
            r.training(root, key, spec), description="No description or task ID", dt=1.0
        )
        if path.exists():
            item = ids.read(path, read_json(path)[ids.DIGEST])
            if item["engine"] != engine or item["training"] != spec["training"]:
                raise ValueError("Different audit")
        else:
            result = fit.Engine(inputs).search()
            item = ids.write(
                path,
                {
                    "engine": engine,
                    "training": spec["training"],
                    "hash": ids.content_hash(result),
                    "size": result["arms_cost"],
                },
            )
        proofs[key] = item[ids.DIGEST]
    return ids.write(
        root / "standalone.json", {"engine": engine, "design": design, "proofs": proofs}
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("design")
    args = p.parse_args()
    print(verify(args.root, args.design))
