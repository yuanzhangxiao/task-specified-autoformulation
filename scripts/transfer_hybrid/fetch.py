"""Verify public input archives, optionally retrieving missing files by pinned URL."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from scripts.formal_evaluation import identity as ids

from .devices import ARCHIVES

MAX_BYTES = 100_000_000


def obtain(path: Path, expected: str, url: str, *, download=False, transfer=urlopen):
    """Never replace an archive or extract arbitrary files from the network."""
    if path.is_symlink():
        raise ValueError("Cannot follow a link")
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        if urlsplit(url).scheme != "https":
            raise ValueError("Expected secure public source")
        request = Request(
            url, headers={"User-Agent": "Mozilla/5.0 (public-data research)"}
        )
        with transfer(request, timeout=180) as response:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError("Insecure redirect")
            content = response.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES or hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Changed or invalid public file {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    if ids.sha(path) != expected:
        raise ValueError(f"Archive differs from protocol {path.name}")


def verify(root: Path, *, download=False):
    for name, (expected, url) in ARCHIVES.items():
        obtain(root / "sources" / name, expected, url, download=download)
    return ids.content_hash(ARCHIVES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    print(verify(a.root, download=a.download))
