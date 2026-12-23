"""Registered removal of individual shape retention in the connected search.

Keep feature measurement, ranking, solver, audit and fallback logic intact.
The single disabled veto is shapes.lost, including its use in simplification
and the final joint checks. Thus the simplifier retains the response-preserving
pool. Changed admissions can affect the later incumbent, focus and work.
Landmark reversals, repeated signed misses and response guards stay active.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock, get_ident

from autoformalism.staged_topology import content_hash
from scripts.feature_revision import features
from scripts.protected_rehearsal import connected, run, shapes

_ACTIVE = Lock()
VERSION = "remove-individual-shape-veto-1"


def identity() -> dict:
    """Bind the frozen implementation and the isolated intervention."""
    return {
        "arm": VERSION,
        "connected": connected.identity(),
        "control": content_hash(Path(__file__).read_text()),
        "features": content_hash(Path(features.__file__).read_text()),
    }


@contextmanager
def _without_veto() -> Iterator[None]:
    """Scope the intervention to one synchronous search per worker process."""
    if not _ACTIVE.acquire(blocking=False):
        raise RuntimeError("Overlapping unprotected searches in one worker")
    original = shapes.lost
    owner = get_ident()

    def validate_only(before: dict, after: dict) -> list[str]:
        # The frozen helper also rejects changes to measured test definitions.
        losses = original(before, after)
        if get_ident() != owner:
            return losses
        if any(not issue.startswith("feature/") for issue in losses):
            raise ValueError("Unexpected non-feature veto")
        return []

    try:
        shapes.lost = validate_only
        yield
    finally:
        shapes.lost = original
        _ACTIVE.release()


def _changes(before: dict, after: dict) -> dict:
    """Report the actual changes only after restoring the original comparator."""
    old, _ = features._passed(before)
    new, _ = features._passed(after)
    return {
        "lost_checks": shapes.lost(before, after),
        "gained_checks": shapes.lost(after, before),
        "lost_features": sorted(old - new),
        "gained_features": sorted(new - old),
    }


def _work(slot: dict) -> dict:
    """Separate solver calls, audit integrations and extra derivative replays."""
    return {
        "tag": slot["tag"],
        "status": slot["status"],
        "calls": slot["calls"],
        "audits": len(slot["audits"]),
        "integrations": slot.get("integrations", 0),
        "derivative_replays": slot.get("derivative_replays", 0),
    }


def select(study: shapes.Study | None, proof: dict, folder: Path, key: str) -> dict:
    """Use a fresh arm-specific slot namespace under the caller's dataset pin."""
    if study is None:
        data = {"result": None, "reason": "unavailable_equation_adapter"}
    else:
        with _without_veto():
            data = connected.select(study, proof, folder, content_hash([VERSION, key]))
    result = data["result"]
    if result is None:
        return {
            "eligible": False,
            "status": "unchanged",
            "reason": data["reason"],
            "rule": None,
            "graph": None,
            "report": None,
            "slots": [],
            "details": {},
        }

    prefix = data["prefix"]
    slots = prefix["slots"] + result["slots"]
    if run.budget(slots) != result["effort"]:
        raise ValueError("Unprotected effort differs from the frozen slot accounting")
    stages = prefix["stages"]
    final = result["report"]
    recovery = result["recovery"]
    screen = recovery["graph"] or {}
    return {
        "eligible": True,
        "rule": result["rule"],
        "graph": result["graph"],
        "report": final,
        "slots": [_work(s) for s in slots],
        "status": recovery["outcome"],
        "reason": recovery["outcome"],
        "details": {
            "grid": prefix["grid"],
            "effort": result["effort"],
            "metrics": result["metrics"],
            "ranking": {k: v for k, v in prefix["profiles"].items() if k != "pool"},
            "response_refit": recovery["refit"],
            "response_screen": {
                k: v for k, v in screen.items() if k not in {"ranked", "attempts"}
            },
            "features": {
                "individual": shapes.counts(final),
                "complete": features.summarize(final),
                "parent_to_final": _changes(
                    stages["parent"]["review"]["report"], final
                ),
                "expanded_to_simple": _changes(
                    stages["expanded"]["review"]["report"], result["start_report"]
                ),
                "simple_to_final": _changes(result["start_report"], final),
            },
        },
    }
