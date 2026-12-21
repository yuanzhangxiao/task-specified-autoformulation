"""What happens if all numeric unary operators also enter deterministic search?"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import process_time

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import experiment, formula, profile, search

PLAN = experiment.PLAN.with_name("PHASE_C_OPEN_EXPANSION_ACCESS.md")


def registry() -> list[str]:
    return [f"{name}(A*X+B*Y)" for name in sorted(formula.UNARY)]


def _pin(folder: Path, study: str) -> str:
    return locks.pin(
        folder,
        {"parent": study, "registry": registry()},
        {
            "base": experiment.identity(),
            "access": content_hash(Path(__file__).read_text()),
            "plan": content_hash(PLAN.read_text()),
        },
    )


def _blocks(info: dict) -> dict:
    train = search.Training.make(info)
    names = registry()
    runs = []
    for k in range(0, len(names), search.WIDTH):
        start = process_time()
        profiles = [
            profile.optimize(train.problem, t, train.pair, train.axis, "registry")
            for t in names[k : k + search.WIDTH]
        ]
        block = search.joint(train, profiles)
        runs.append(
            block
            | {
                "cpu": process_time() - start,
                "block": len(runs) + 1,
                "method": "registry",
            }
        )
    return {"blocks": runs}


def _one(arg):
    root, pin, key, info = arg
    record = locks.stage(root, key, content_hash([pin, key]), lambda: _blocks(info))
    return key, content_hash(record)


def train(root: Path, workers: int) -> dict:
    study, rows = experiment.read(root / "prompts", replies=False)
    folder = root / "registry"
    with _lock(folder):
        pin = _pin(folder, study["artifact_sha256"])
        with ProcessPoolExecutor(max_workers=workers) as pool:
            hashes = dict(
                pool.map(_one, [(folder, pin, k, v) for k, v in rows.items()])
            )
        return sealed_write(folder / "summary.json", {"plan": pin, "items": hashes})


def choice(first: dict, blocks: list[dict], allowance: float) -> dict:
    options = [first, *blocks]
    spent = np.cumsum([b["cpu"] for b in options])
    if (
        not np.isfinite(spent).all()
        or spent[0] > allowance
        or np.any(np.diff(spent) < 0)
    ):
        raise ValueError("Wrong CPU budget")
    n = int(np.searchsorted(spent, allowance, side="right"))
    pos = search.best_index(options[:n])
    return {
        "count": n,
        "index": pos,
        "seconds": float(spent[n - 1]),
        "winner": options[pos]["winner"],
    }


def load(root: Path, records: dict) -> dict:
    folder = root / "registry"
    pin = _pin(
        folder, sealed_read(root / "prompts" / "summary.json")["artifact_sha256"]
    )
    summary = sealed_read(folder / "summary.json")
    if summary["plan"] != pin or set(summary["items"]) != set(records):
        raise ValueError("Missing registry control")
    for key, row in records.items():
        rec = sealed_read(folder / (key + ".json"))
        if rec["plan"] != content_hash([pin, key]) or summary["items"][
            key
        ] != content_hash(rec["value"]):
            raise ValueError("Changed registry checkpoint")
        blocks = rec["value"]["blocks"]
        if [f["family"] for b in blocks for f in b["offers"]] != registry():
            raise ValueError("Different operation inventory")
        row["registry"] = blocks
        for draw in row["decisions"].values():
            draw["registry"] = choice(
                row["blocks"][0], blocks, draw["choices"]["allowance"]
            )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    print(train(args.root, args.workers)["artifact_sha256"])
