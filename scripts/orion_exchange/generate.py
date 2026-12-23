"""Register new private blocks and publish their manifest only after sealing."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from scripts.orion_assessment import records as io
from scripts.orion_assessment.generate import validate

from . import receipts, simulation


def _block(root: Path, pin: str, d: dict, *, build: bool) -> dict:
    path = root / "private" / "blocks" / (d["block"] + ".json")
    if build and not path.exists():
        body = {
            "registration": pin,
            "id": d["block"],
            "packets": simulation.generate(d),
        }
        io.save(path, io.encode({"body": body, "checksum": io.digest(io.encode(body))}))
    cached = io.read(path)
    body = cached["body"]
    if (
        io.digest(io.encode(body)) != cached["checksum"]
        or body["registration"] != pin
        or body["id"] != d["block"]
        or set(body["packets"]) != set(d["ids"].values())
    ):
        raise ValueError("Corrupt simulation checkpoint")
    return body["packets"]


def collect(root: Path, pin: str, *, build: bool) -> tuple[dict, dict, dict]:
    """Resume by system, requiring a complete matched measurement block."""
    designs = io.read(root / "private" / "registration.json", pin)["designs"]
    packets, truth = {}, {}
    streams, blocks = set(), set()
    for d in designs:
        if d["block"] in blocks or set(d["ids"]) != set(simulation.LAWS):
            raise ValueError("Reused block or missing measurement")
        blocks.add(d["block"])
        for seed in (d["signal_seed"], d["noise_seed"]):
            if seed in streams:
                raise ValueError("Reused random stream")
            streams.add(seed)
        batch = _block(root, pin, d, build=build)
        for law, name in d["ids"].items():
            if name in packets:
                raise ValueError("Reused ID")
            validate(batch[name])
            packets[name] = io.encode(batch[name])
            truth[name] = {
                **{k: d[k] for k in ("label", "stratum", "family", "block", "repeat")},
                "noise": law,
                "exchangeable": law != "violation",
            }
    if not packets:
        raise ValueError("Empty design")
    return packets, truth, {k: io.digest(v) for k, v in packets.items()}


def prepare(root: Path) -> dict:
    """Fix design before generating a single packet. Leave publication separate."""
    private = root / "private"
    registration = {
        "version": receipts.VERSION,
        "sources": receipts.sources(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "designs": simulation.designs(),
    }
    pin = io.save(private / "registration.json", io.encode(registration))
    _, truth, index = collect(root, pin, build=True)
    plan = {
        "version": receipts.VERSION,
        "sources": registration["sources"],
        "registration": pin,
        "truth": io.save(private / "truth.json", io.encode(truth)),
        "manifest": io.digest(io.encode(index)),
        "count": len(index),
    }
    sha = io.save(root / "protocol.json", io.encode(plan))
    return {"count": len(index), "protocol": sha, "manifest": plan["manifest"]}


def release(root: Path, expected: str) -> dict:
    """Verify the entire private panel and pins before any public output."""
    plan = receipts.protocol(root, expected)
    packets, truth, index = collect(root, plan["registration"], build=False)
    if (
        len(packets) != plan["count"]
        or io.digest(io.encode(index)) != plan["manifest"]
        or io.read(root / "private" / "truth.json", plan["truth"]) != truth
    ):
        raise ValueError("Registered panel mismatch")
    public = root / "public"
    for k in sorted(index):
        io.save(public / (k + ".json"), packets[k])
    io.save(root / "manifest.json", io.encode(index))
    io.public(root, plan)
    return {
        "count": len(index),
        "protocol": expected,
        "manifest": plan["manifest"],
        "public": str(public),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "release"])
    parser.add_argument("--root", type=Path, default=receipts.DEFAULT)
    parser.add_argument("--protocol")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.root)
    elif args.protocol:
        result = release(args.root, args.protocol)
    else:
        parser.error("release requires --protocol")
    print(io.encode(result).decode().strip())


if __name__ == "__main__":
    main()
