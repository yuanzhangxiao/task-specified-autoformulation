"""Build an answer-free paired public cohort and freeze both arms before evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import formal_relations as relations
from autoformalism.staged_topology import content_hash
from scripts import run_formal_reader as earlier
from scripts import staged_reader_aces as gpu

ROOT = Path("output/staged-reader-20261216")


def cases(root: Path) -> dict:
    """Keep the earlier channel groups and locations fixed in both arms."""
    tasks = earlier.cases(earlier.ROOT)
    public = json.loads((root / "novel/prompts.json").read_text())
    for key, item in public.items():
        data = {
            "lines": earlier.lang.clauses.clauses(item["text"]),
            "channels": item["channels"],
        }
        tasks["novel/" + key] = {"data": data, "spans": None}
    for row in tasks.values():
        data = row["data"]
        row["data"] = {k: data[k] for k in ("lines", "channels")}
        earlier._public_inventory(row["data"])
        names = earlier.lang.validate(row["data"])
        if set(names) & {"?", "none", "latent"}:
            raise ValueError("Reserved role placeholder in the channel inventory")
    return tasks


def build(root: Path) -> dict:
    """Give ACES only public material. Keep the group index on the local machine."""
    tasks = cases(root)
    order = sorted(
        tasks, key=lambda k: (-len(tasks[k]["data"]["lines"]), content_hash(k))
    )
    mapping = {f"d{i:03d}": key for i, key in enumerate(order)}
    public = {n: tasks[key] for n, key in mapping.items()}
    gpu._validate(public)
    gpu._write(root / "public.json", gpu._encode(public))
    return sealed_write(
        root / "index.json",
        {
            "map": mapping,
            "public": content_hash(public),
            "source": content_hash(Path(__file__).read_text()),
        },
    )


def freeze(root: Path) -> dict:
    """Recompute every query locally from receipts before compiling scientific roles."""
    plan = sealed_read(root / "index.json")
    if build(root) != plan:
        raise ValueError("Different public cases")
    identity = gpu.prepare(root)
    gpu.replay(root, identity)
    frozen = {}
    for arm in gpu.ARMS:
        parsed = gpu._parse((root / arm / "parsed.json").read_bytes())
        if parsed.keys() != plan["map"].keys():
            raise ValueError("Missing or extra document")
        contracts = {}
        for n, key in plan["map"].items():
            record = parsed[n]
            contracts[key] = relations.compile_contract(record, record["relations"])
        frozen[arm] = sealed_write(
            root / arm / "contracts.json",
            {
                "public": plan["artifact_sha256"],
                "run": identity,
                "arm": arm,
                "compiler": content_hash(Path(relations.__file__).read_text()),
                "parsed": content_hash(parsed),
                "tasks": contracts,
            },
        )["artifact_sha256"]
    return sealed_write(root / "both.json", {"contracts": frozen, "run": identity})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    item = freeze(args.root) if args.freeze else build(args.root)
    print(item["artifact_sha256"], len(item.get("map", {})) or item["contracts"])
