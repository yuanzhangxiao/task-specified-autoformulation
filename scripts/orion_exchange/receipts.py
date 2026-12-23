"""Content-addressed receipts for the new exercise only."""

from __future__ import annotations

from pathlib import Path

from scripts.orion_assessment import records as io

DEFAULT = Path("output/orion-exchange-20261223")
VERSION = "orion-exchange-1"
DOC = Path("docs/PHASE_C_ORION_EXCHANGE.md")


def sources() -> dict:
    """Bind the protocol and both local and reused source bytes."""
    current = Path(__file__).parent
    files = [DOC, *current.glob("*.py"), *Path(io.__file__).parent.glob("*.py")]
    return {
        f"{p.parent.name}/{p.name}": io.digest(p.read_bytes()) for p in sorted(files)
    }


def protocol(root: Path, expected: str) -> dict:
    """Reject a different preregistration before reviewing any predictions."""
    plan = io.read(root / "protocol.json", expected)
    if plan["version"] != VERSION or plan["sources"] != sources():
        raise ValueError("Exchange study protocol or source mismatch")
    return plan
