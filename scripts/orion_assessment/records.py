"""Strict JSON and immutable content receipts. No estimator dependency."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

DEFAULT = Path("output/orion-assessment-20261223")
VERSION = "orion-assessment-1"
CLASSES = ("N", "C", "H")
DOC = Path("docs/PHASE_C_ORION_ASSESSMENT.md")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(data: object) -> bytes:
    return (
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def _object(items: list[tuple]) -> dict:
    if len(dict(items)) != len(items):
        raise ValueError("Duplicate JSON key")
    return dict(items)


def decode(raw: bytes) -> dict:
    value = json.loads(raw, object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    encode(value)  # Reject all non-finite values, including overflow in exponents.
    return value


def read(path: Path, expected: str | None = None) -> dict:
    raw = path.read_bytes()
    if path.is_symlink() or (expected is not None and digest(raw) != expected):
        raise ValueError(f"Changed file or reference: {path.name}")
    return decode(raw)


def save(path: Path, raw: bytes) -> str:
    """Create a complete immutable file or verify the original bytes on resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as f:
            f.write(raw)
            f.flush()
            with suppress(FileExistsError):
                os.link(f.name, path)
    if path.is_symlink() or path.read_bytes() != raw:
        raise ValueError(f"Conflicting receipt: {path.name}")
    return digest(raw)


def sources() -> dict:
    base = Path(__file__).parent
    return {p.name: digest(p.read_bytes()) for p in (DOC, *sorted(base.glob("*.py")))}


def protocol(root: Path, expected: str) -> dict:
    record = read(root / "protocol.json", expected)
    if record["version"] != VERSION or record["sources"] != sources():
        raise ValueError("Unregistered code or protocol")
    return record


def public(root: Path, plan: dict) -> dict:
    """Validate the byte manifest and all public files without reading answers."""
    index = read(root / "manifest.json", plan["manifest"])
    directory = root / "public"
    if (
        len(index) != plan["count"]
        or not index
        or not all(re.fullmatch("[a-f0-9]{24}", k) for k in index)
        or {p.name for p in directory.iterdir()} != {k + ".json" for k in index}
    ):
        raise ValueError("Unexpected public roster")
    for name, sha in index.items():
        read(directory / (name + ".json"), sha)
    return index
