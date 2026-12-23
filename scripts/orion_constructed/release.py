"""Publish B measurements only once the externally frozen A receipt is supplied."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.orion_assessment import records as io

from . import receipts


def release(root: Path, protocol: str, bank: Path, expected: str) -> dict:
    """Check the bank's raw digest, bind it once and never expose class labels."""
    plan = receipts.plan(root, protocol)
    index = io.public(root, plan)
    receipts.sealed_input(bank, expected)
    lock = receipts.gate(protocol, plan, expected)
    io.save(root / "private" / "bank-lock.json", io.encode(lock))
    held = io.read(root / "private" / "held.json", plan["b"])
    if set(held) != set(index) or io.digest(io.encode(held)) != plan["b"]:
        raise ValueError("Invalid B roster")
    for n, row in held.items():
        packet = io.read(root / "public" / (n + ".json"), index[n])
        if (
            set(row) != {"y"}
            or len(row["y"]) != len(packet["b"]["x"])
            or any(
                len(y) != len(packet["time"]) or y[0] != packet["a"]["y"][0][0]
                for y in row["y"]
            )
        ):
            raise ValueError("B dimensions or start mismatch")
    io.save(root / "b.json", io.encode(held))
    sha = io.save(root / "b-release.json", io.encode(lock))
    return {**lock, "release": sha}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=receipts.ROOT)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    print(
        io.encode(release(args.root, args.protocol, args.bank, args.sha256))
        .decode()
        .strip()
    )


if __name__ == "__main__":
    main()
