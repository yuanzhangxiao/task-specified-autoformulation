"""Require all rankings before nonlinear fits and all fits before assessment."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import domain

from . import fitting, packets, policies, resume, screen, validity

SHUFFLE_SEEDS = (2701, 3701, 4701)
ARGUMENT_SEED = 68012


def identity() -> dict:
    return {
        "controls": content_hash(
            packets.PLAN.with_name("PHASE_C_SHAPE_ARGUMENTS_CONTROLS.md").read_text()
        ),
        "requests": packets.identity(),
        "code": {
            f.name: content_hash(f.read_text())
            for f in [
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (screen, policies, fitting, domain, validity, resume)
                ),
            ]
        },
    }


def allocate(records: dict, block_size: int) -> dict:
    """Shuffling uses block membership only for the negative control."""
    names = sorted(records)
    shuffled = {
        k: policies.permute(len(names), block_size, s)
        for k, s in zip(policies.NULLS, SHUFFLE_SEEDS, strict=True)
    }
    plans = {}
    for i, key in enumerate(names):
        donors = {"lm": key, **{k: names[order[i]] for k, order in shuffled.items()}}
        requests = {
            j: {k: records[name]["draws"][j]["forms"] for k, name in donors.items()}
            for j in records[key]["draws"]
        }
        plans[key] = {
            "donors": donors,
            "operations": requests,
            "seed": ARGUMENT_SEED + i,
        }
    return plans


def _case(task: tuple) -> tuple[str, str]:
    root, stage, tag, name, info, job = task

    def compute():
        if stage == "rank":
            assignments = policies.assign(info, job["operations"], job["seed"])
            return {"assignment": assignments, "donors": job["donors"]}
        if stage == "fit":
            return fitting.fit(info, job["assignment"])
        raise ValueError("Unexpected phase")

    result = locks.stage(root, name, tag, compute)
    return name, content_hash(result)


def _read(folder: Path, pin: str, tasks: list[tuple]) -> tuple[dict, dict]:
    manifest = sealed_read(folder / "index.json")
    if manifest["plan"] != pin or set(manifest["items"]) != {t[3] for t in tasks}:
        raise ValueError("Wrong or incomplete training manifest")
    data = {}
    for _, _, tag, name, _, _ in tasks:
        entry = sealed_read(folder / (name + ".json"))
        if (
            entry["plan"] != tag
            or content_hash(entry["value"]) != manifest["items"][name]
        ):
            raise ValueError("Training stage changed")
        data[name] = entry["value"]
    return manifest, data


def _phase(
    root: Path, stage: str, prior: dict, records: dict, plans: dict, workers: int | None
) -> tuple[dict, dict]:
    folder = root / stage
    cfg = {
        "previous": prior["artifact_sha256"],
        "replies": content_hash({k: v["draws"] for k, v in records.items()}),
    }
    with _lock(folder):
        pin = locks.pin(folder, cfg, identity())
        tasks = [
            (folder, stage, content_hash([pin, k, plans[k]]), k, r, plans[k])
            for k, r in records.items()
        ]
        if workers is not None:
            items = {}
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for k, digest in pool.map(_case, tasks):
                    items[k] = digest
                    print(k, stage, "sealed", flush=True)
            sealed_write(folder / "index.json", {"plan": pin, "items": items})
        return _read(folder, pin, tasks)


def execute(root: Path, *, stage: str = "read", workers: int = 1) -> tuple[dict, dict]:
    """A read requires intact provider logs, rank tables and sealed fitting records."""
    if stage not in ("rank", "fit", "read") or workers < 1:
        raise ValueError("Invalid execution configuration")
    info, records = resume.records(root / "prompts")
    plans = allocate(records, packets.config()["block_size"])
    choices, ranked = _phase(
        root, "rank", info, records, plans, workers if stage == "rank" else None
    )
    if stage == "rank":
        return choices, ranked
    trained, results = _phase(
        root, "fit", choices, records, ranked, workers if stage == "fit" else None
    )
    for name, row in records.items():
        row["plan"] = ranked[name]
        row["fits"] = results[name]
    return trained, records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("rank", "fit", "read"))
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    manifest, rows = execute(args.root, stage=args.stage, workers=args.workers)
    print(json.dumps({"cases": len(rows), "sha256": manifest["artifact_sha256"]}))


if __name__ == "__main__":
    main()
