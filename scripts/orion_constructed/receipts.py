"""Independent source identities and content-addressed stage commitments."""

from __future__ import annotations

from pathlib import Path

from scripts.orion_assessment import records as io

ROOT = Path("output/orion-constructed-20261223")
DOC = Path("docs/PHASE_C_ORION_CONSTRUCTED.md")
VERSION = "orion-constructed-1"


def sources() -> dict:
    base = Path(__file__).parent
    deps = base.parent / "orion_assessment"
    exchange = base.parent / "orion_exchange"
    files = [
        DOC,
        *base.glob("*.py"),
        *(deps / k for k in ("__init__.py", "records.py", "score.py")),
        *(exchange / k for k in ("__init__.py", "receipts.py", "score.py")),
    ]
    return {
        f"{p.parent.name}/{p.name}": io.digest(p.read_bytes()) for p in sorted(files)
    }


def plan(root: Path, expected: str) -> dict:
    record = io.read(root / "protocol.json", expected)
    if record["version"] != VERSION or record["sources"] != sources():
        raise ValueError("Unregistered study or source")
    return record


def sealed_input(path: Path, expected: str) -> bytes:
    """Require the exact nonempty external receipt or decision bytes."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked external file")
    raw = path.read_bytes()
    if not raw.strip() or io.digest(raw) != expected:
        raise ValueError("External digest mismatch")
    return raw


def gate(protocol: str, record: dict, bank: str) -> dict:
    """Link the two stages without storing the constructor's files."""
    return {
        "protocol": protocol,
        "manifest": record["manifest"],
        "bank": bank,
        "b": record["b"],
        "count": record["count"],
    }
