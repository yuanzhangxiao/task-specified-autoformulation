"""When did a file exist at the latest? Read its public time stamp.

    python -m scripts.benchmark_expansion.stamp docs/final_test_announcement.json

OpenTimestamps puts the digest of a file into a block of the Bitcoin chain. The file
``NAME.ots`` holds the way from one to the other: additions and digests that begin with
the digest of the file and end with the number that stands in the header of a block.
Nobody can find such a way to a block that exists already. So the file is older than the
block, and nobody has to trust us or the makers of the stamp.

This reader follows the way itself. It knows the three steps that a present stamp needs.
A way with another step is not followed, and leads to no block. Then two explorers of
the chain, run by different people, are asked for the header of the block. The time in a
header can be wrong by two hours, so that much is added.

A stamp shows that a file existed. It does not show that the file was public, or that no
other file was stamped as well.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

from autoformalism.benchmarks.expansion import beacon

MAGIC = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94\x01"
DIGEST, APPEND, PREPEND, FORK, END = 0x08, 0xF0, 0xF1, 0xFF, 0x00
OTHERS = (0x02, 0x03, 0x67, 0xF2, 0xF3)  # older digests, and turning a text around
BITCOIN = bytes.fromhex("0588960d73d71901")
EXPLORERS = ("https://blockstream.info/api", "https://mempool.space/api")
SLACK = timedelta(hours=2)
DEEPEST = 200  # operations from a file to a block; there are about fifty


class _Bytes:
    """The bytes of a stamp, read from the front."""

    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, size: int) -> bytes:
        found = self.data[self.at : self.at + size]
        if len(found) != size:
            raise ValueError("the stamp ends too early")
        self.at += size
        return found

    def number(self) -> int:
        value = shift = 0
        while True:
            (byte,) = self.take(1)
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value
            if shift > 63:
                raise ValueError("the stamp holds an endless number")


def _follow(
    source: _Bytes, value: bytes | None, found: dict[int, str], left: int
) -> None:
    """Go on from one value to every end behind it, and note the blocks.

    Behind a step that this reader does not know, the value is None.
    """
    if left < 0:
        raise ValueError("the stamp has too many steps")
    more = True
    while more:
        (tag,) = source.take(1)
        more = tag == FORK  # another way from the same value comes after this one
        if more:
            (tag,) = source.take(1)
        if tag == END:
            kind, claim = source.take(8), _Bytes(source.take(source.number()))
            if kind == BITCOIN and value is not None:
                found[claim.number()] = value[::-1].hex()
            continue
        if tag not in (DIGEST, APPEND, PREPEND, *OTHERS):
            raise ValueError(f"the stamp holds an unknown step {tag:#04x}")
        extra = source.take(source.number()) if tag in (APPEND, PREPEND) else b""
        following = None
        if value is not None and tag not in OTHERS:
            following = value + extra if tag == APPEND else extra + value
            following = sha256(value).digest() if tag == DIGEST else following
        _follow(source, following, found, left - 1)


def blocks(stamp: bytes, content: bytes) -> dict[int, str]:
    """The blocks that a stamp names for this content: height and Merkle root."""
    source, digest = _Bytes(stamp), sha256(content).digest()
    if source.take(len(MAGIC)) != MAGIC or source.take(1)[0] != DIGEST:
        raise ValueError("this is no stamp of the known kind")
    if source.take(len(digest)) != digest:
        raise ValueError("the stamp belongs to another file")
    found: dict[int, str] = {}
    _follow(source, digest, found, DEEPEST)
    if source.at != len(stamp):
        raise ValueError("the stamp holds something after its end")
    return found


def _ask(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "stamp-reader/1"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return reply.read().decode()


def existed(path: Path, ask: Callable[[str], str] = _ask) -> datetime:
    """The time at which a file existed for certain, from ``NAME.ots`` beside it."""
    stamp = path.with_name(path.name + ".ots")
    if not stamp.exists():
        raise ValueError(f"{path} has no stamp: {stamp.name} is missing")
    found = blocks(stamp.read_bytes(), path.read_bytes())
    if not found:
        raise ValueError(f"{stamp.name} leads to no block yet; complete it (upgrade)")
    height, times = min(found), []
    for explorer in EXPLORERS:
        try:
            name = ask(f"{explorer}/block-height/{height}").strip()
            header = json.loads(ask(f"{explorer}/block/{name}"))
            root, time = header["merkle_root"], header["timestamp"]
        except (OSError, LookupError, TypeError, ValueError) as error:
            raise ValueError(f"{explorer} gave no answer, try again: {error}") from None
        if root != found[height]:
            raise ValueError(f"{stamp.name} does not lead to block {height}")
        times.append(datetime.fromtimestamp(time, UTC))
    return max(times) + SLACK


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    try:
        moment = existed(path)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    print(f"{path.name} existed at {beacon.written(moment)}, says a block of Bitcoin")


if __name__ == "__main__":
    main()
