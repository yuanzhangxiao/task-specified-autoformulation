"""Prepare the blind challenge privately, then publish the committed files."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from . import records as io
from . import systems


def validate(packet: dict) -> None:
    """Check the public schema and shared exact preparation across both panels."""
    if set(packet) != {"a", "b", "time", "sd", "query"}:
        raise ValueError("Unexpected packet schema")
    grid = np.asarray(packet["time"])
    if (
        not 17 <= len(grid) <= 65
        or not np.array_equal(grid, np.linspace(0, 1, len(grid)))
        or packet["query"] not in (0, 1)
        or not 0 < packet["sd"] < np.inf
    ):
        raise ValueError("Invalid grid or design")
    initial = None
    for part in ("a", "b"):
        panel = packet[part]
        x, y = np.asarray(panel["x"]), np.asarray(panel["y"])
        if (
            set(panel) != {"x", "y"}
            or x.shape != (systems.EVENTS, 2, len(grid))
            or y.shape != (systems.EVENTS, len(grid))
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid panel")
        starts = np.column_stack((x[:, :, 0], y[:, 0]))
        if initial is None:
            initial = starts[0]
        if not np.all(starts == initial):
            raise ValueError("Preparation is not common")


def _panels(d: dict) -> dict:
    """Generate independent observation noise for each system and panel."""
    g = np.random.default_rng(d["signal_seed"])
    schedules = {part: systems.commands(d, g) for part in ("a", "b")}
    packets, means = {}, {}
    for m in d["members"]:
        systems.witness(d, m["label"])
        rng = np.random.default_rng(m["noise_seed"])
        packet = {key: d[key] for key in ("time", "query", "sd")}
        for part, x in schedules.items():
            y = systems.response(d, m["label"], x)
            if not np.array_equal(y, means.setdefault(part, y.copy())):
                raise ValueError("Counterpart distributions differ")
            y[:, 1:] += rng.normal(0.0, d["sd"], size=y[:, 1:].shape)
            packet[part] = {"x": x.tolist(), "y": y.tolist()}
        validate(packet)
        packets[m["name"]] = packet
    return packets


def _block(root: Path, registration: str, i: int, d: dict, *, build: bool) -> dict:
    path = root / "private" / "blocks" / f"{i:04d}.json"
    if build and not path.exists():
        body = {"registration": registration, "index": i, "packets": _panels(d)}
        io.save(path, io.encode({"body": body, "checksum": io.digest(io.encode(body))}))
    checkpoint = io.read(path)
    body = checkpoint["body"]
    if (
        checkpoint["checksum"] != io.digest(io.encode(body))
        or body["registration"] != registration
        or body["index"] != i
        or set(body["packets"]) != {m["name"] for m in d["members"]}
    ):
        raise ValueError("Corrupt private checkpoint")
    return body["packets"]


def _collect(root: Path, reg: str, *, build: bool) -> tuple[dict, dict, dict]:
    designs = io.read(root / "private" / "registration.json", reg)["designs"]
    packets, truth = {}, {}
    streams = set()
    for i, d in enumerate(designs):
        if d["signal_seed"] in streams:
            raise ValueError("Reused design stream")
        streams.add(d["signal_seed"])
        block = _block(root, reg, i, d, build=build)
        for m in d["members"]:
            name = m["name"]
            if name in packets or m["noise_seed"] in streams:
                raise ValueError("Reused packet or noise stream")
            streams.add(m["noise_seed"])
            validate(block[name])
            packets[name] = io.encode(block[name])
            truth[name] = {
                "label": m["label"],
                "family": d["family"],
                "stratum": d["stratum"],
                "support": "paired" if len(block) > 1 else "standalone",
                "pair": i if len(block) > 1 else None,
            }
    index = {name: io.digest(raw) for name, raw in packets.items()}
    return packets, truth, index


def prepare(root: Path) -> dict:
    """Preregister the private design and materialize all bytes before disclosure."""
    registration = {
        "version": io.VERSION,
        "sources": io.sources(),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "designs": systems.designs(),
    }
    private = root / "private"
    reg = io.save(private / "registration.json", io.encode(registration))
    _, truth, index = _collect(root, reg, build=True)
    plan = {
        "version": io.VERSION,
        "sources": registration["sources"],
        "registration": reg,
        "truth": io.save(private / "truth.json", io.encode(truth)),
        "manifest": io.digest(io.encode(index)),
        "count": len(index),
    }
    sha = io.save(root / "protocol.json", io.encode(plan))
    return {"protocol": sha, "manifest": plan["manifest"], "count": len(index)}


def release(root: Path, expected: str) -> dict:
    """Publish by opaque ID, independent of latent generation order."""
    plan = io.protocol(root, expected)
    packets, truth, index = _collect(root, plan["registration"], build=False)
    if (
        io.digest(io.encode(index)) != plan["manifest"]
        or io.read(root / "private" / "truth.json", plan["truth"]) != truth
        or plan["count"] != len(index)
    ):
        raise ValueError("Private files differ from commitment")
    directory = root / "public"
    for name in sorted(index):
        io.save(directory / (name + ".json"), packets[name])
    io.save(root / "manifest.json", io.encode(index))
    io.public(root, plan)
    return {
        "protocol": expected,
        "manifest": plan["manifest"],
        "count": len(index),
        "public": str(directory),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "release"])
    parser.add_argument("--root", type=Path, default=io.DEFAULT)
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
