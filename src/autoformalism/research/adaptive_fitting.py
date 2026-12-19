"""Opt-in call accounting and recovery for a single candidate's training fits.

Each numerical start owns its allowance. The pooled and protected solves can
share it, but a second start, a later revision and a retry cannot borrow it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from autoformalism.research import feasible_starts

POLICY = {
    "protocol": "adaptive-training-fit-1",
    "scope": "per start per fit; no transfers between candidates or retries",
    "reserve": "one third, releasable on missing replay or unused protection",
    "feasibility_fractions": list(feasible_starts.FRACTIONS),
    "minimum_separation": feasible_starts.MIN_SEPARATION,
    "references": "declared and registered starting vectors only",
}
_enabled = ContextVar("adaptive_training_fit", default=False)


@contextmanager
def activate() -> Iterator[None]:
    """Scope an experiment to a worker job, including exceptions and nested calls."""
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


def enabled() -> bool:
    return _enabled.get()


def pooled_search(engine, x, weights, budget, reserve, index, attempts):
    """Offer an inactive reserve to invalid seeds, or to a finer-grid replay."""
    others = [a for a in attempts if a["start"] != index]
    # Keep independent optimizations. A sibling's replacement can rule out a
    # duplicate, but its fitted endpoint is never a destination for this start.
    avoid = next(
        (
            a["start_recovery"]["replacement"]
            for a in reversed(others)
            if a.get("start_recovery", {}).get("replacement")
        ),
        None,
    )
    spent = sum(a["calls"] for a in attempts if a["start"] == index)
    # Reaching a second resolution means no coarser checkpoint passed replay.
    return feasible_starts.search(
        engine,
        x,
        weights,
        budget + reserve - spent if spent else budget,
        index=index,
        avoid=avoid,
        reserve=0 if spent else reserve,
    )


def remaining(attempts: list, total: int, starts: int) -> list[int]:
    """Return the exact unspent allowances, including all failed/rescued work."""
    left = [total] * starts
    for t in attempts:
        i, calls = t["start"], t["calls"]
        if not 0 <= i < starts or not 0 <= calls <= left[i]:
            raise ValueError("Invalid attempt or exceeded per-start allowance")
        left[i] -= calls
    return left


def ledger(fit: dict) -> dict:
    """Audit transfers using charged evaluations rather than offered allowances."""
    attempts = fit["attempts"]
    n = len(fit.get("starts", ()))
    total = fit["calls_per_start"]
    reserve = total // 3
    left = remaining(attempts, total, n)
    pooled = remaining([a for a in attempts if a["stage"] == "pooled"], total, n)
    if sum(left) + fit["search_calls"] != total * n:
        raise ValueError("Inconsistent per-start accounting")
    recoveries = [a for a in attempts if "start_recovery" in a]
    return {
        "protocol": POLICY["protocol"],
        "start_rescues": len(recoveries),
        "restored": sum(
            int(a["start_recovery"]["restored"] and "report" in a) for a in recoveries
        ),
        "probe_calls": sum(a["start_recovery"]["probe_calls"] for a in recoveries),
        "pooled_extra_calls": sum(max(0, reserve - x) for x in pooled),
        "protected_extra_calls": sum(
            max(0, p - x - reserve) for p, x in zip(pooled, left, strict=True)
        ),
        "remaining_after_pooled": pooled,
        "unspent": left,
    }
