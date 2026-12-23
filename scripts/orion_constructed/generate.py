"""Register all private measurements, publish only A and the two designs."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from scripts.orion_assessment import records as io

from . import design, mechanism, receipts


def simulate(d: dict) -> dict:
    """Keep each arm's training and held measurements in different records."""
    panels = {k: design.commands(d, k) for k in ("a", "b")}
    for x in panels.values():
        design.verify(d, x)
    means, packets = {}, {}
    for m in d["members"]:
        mechanism.certify(d, m["label"])
        packet = {k: d[k] for k in ("time", "query", "sd")}
        observations = {}
        for panel, x in panels.items():
            clean = mechanism.clean(d, m["label"], x)
            if not np.array_equal(clean, means.setdefault(panel, clean)):
                raise ValueError("Paired systems disagree on the experimental design")
            rng = np.random.default_rng(m["noise"][panel])
            y = clean.copy()
            y[:, 1:] += rng.normal(0, d["sd"], size=y[:, 1:].shape)
            if not np.isfinite(y).all() or not np.all(y[:, 0] == d["start"]):
                raise ValueError("Invalid measurement or preparation")
            packet[panel] = {"x": x.tolist()}
            observations[panel] = {"y": y.tolist()}
        packet["a"].update(observations["a"])
        packets[m["name"]] = {"public": packet, "held": observations["b"]}
    return packets


def _block(root: Path, pin: str, d: dict, build: bool) -> dict:
    path = root / "private" / "blocks" / (d["block"] + ".json")
    if build and not path.exists():
        body = {"pin": pin, "block": d["block"], "packets": simulate(d)}
        io.save(path, io.encode({"body": body, "sha": io.digest(io.encode(body))}))
    check = io.read(path)
    body = check["body"]
    if (
        io.digest(io.encode(body)) != check["sha"]
        or body["pin"] != pin
        or body["block"] != d["block"]
        or set(body["packets"]) != {m["name"] for m in d["members"]}
    ):
        raise ValueError("Changed block receipt")
    return body["packets"]


def collect(root: Path, registration: str, *, build: bool) -> tuple[dict, dict, dict]:
    """Resume a full panel without ever consulting an inferred class."""
    roster = io.read(root / "private" / "registration.json", registration)["designs"]
    packets, answers, truth = {}, {}, {}
    blocks, streams = set(), set()
    for d in roster:
        if d["block"] in blocks:
            raise ValueError("Repeated block")
        blocks.add(d["block"])
        seeds = [
            *d["signals"].values(),
            *(s for m in d["members"] for s in m["noise"].values()),
        ]
        if len(set(seeds)) != len(seeds) or streams.intersection(seeds):
            raise ValueError("Reused random draw")
        streams.update(seeds)
        batch = _block(root, registration, d, build)
        for m in d["members"]:
            n = m["name"]
            record = batch[n]
            packet = record["public"]
            if (
                n in packets
                or set(packet) != {"time", "query", "sd", "a", "b"}
                or set(packet["a"]) != {"x", "y"}
                or set(packet["b"]) != {"x"}
                or set(record["held"]) != {"y"}
            ):
                raise ValueError("Repeated ID or invalid panel separation")
            packets[n] = io.encode(packet)
            answers[n] = record["held"]
            paired = len(d["members"]) == 2
            truth[n] = {
                **{k: d[k] for k in ("block", "stratum", "family")},
                "label": m["label"],
                "support": "paired" if paired else "standalone",
                "pair": d["block"] if paired else None,
            }
    return packets, answers, truth


def _manifest(packets: dict) -> bytes:
    if not packets:
        raise ValueError("No packets")
    return io.encode({n: io.digest(raw) for n, raw in packets.items()})


def prepare(root: Path) -> dict:
    """Bind streams before simulation, then bind all bytes before publication."""
    private = root / "private"
    reg = {
        "version": receipts.VERSION,
        "sources": receipts.sources(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "designs": design.designs(),
    }
    pin = io.save(private / "registration.json", io.encode(reg))
    packets, answers, truth = collect(root, pin, build=True)
    record = {
        "version": receipts.VERSION,
        "sources": reg["sources"],
        "registration": pin,
        "truth": io.save(private / "truth.json", io.encode(truth)),
        "b": io.save(private / "held.json", io.encode(answers)),
        "manifest": io.digest(_manifest(packets)),
        "count": len(packets),
    }
    sha = io.save(root / "protocol.json", io.encode(record))
    return {
        "protocol": sha,
        **{k: record[k] for k in ("count", "manifest", "b", "truth")},
    }


def publish(root: Path, expected: str) -> dict:
    """Release the blinded packets in lexical ID order after verifying every pin."""
    plan = receipts.plan(root, expected)
    packets, answers, truth = collect(root, plan["registration"], build=False)
    index = _manifest(packets)
    if (
        len(packets) != plan["count"]
        or io.digest(index) != plan["manifest"]
        or truth != io.read(root / "private" / "truth.json", plan["truth"])
        or answers != io.read(root / "private" / "held.json", plan["b"])
    ):
        raise ValueError("Changed generation or manifest")
    for name in sorted(packets):
        io.save(root / "public" / (name + ".json"), packets[name])
    io.save(root / "manifest.json", index)
    io.public(root, plan)
    return {"protocol": expected, "manifest": plan["manifest"], "count": plan["count"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "publish"))
    parser.add_argument("--root", type=Path, default=receipts.ROOT)
    parser.add_argument("--protocol")
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare(args.root)
    elif args.protocol:
        result = publish(args.root, args.protocol)
    else:
        parser.error("publication requires --protocol")
    print(io.encode(result).decode().strip())


if __name__ == "__main__":
    main()
