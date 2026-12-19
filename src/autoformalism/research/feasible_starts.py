"""Bounded recovery of a pooled start that supplied no admissible checkpoint.

Probe only the fitting rows with the same integrator, weights and sampled
domain checks as the solver. A usable replacement starts a new solve. It
cannot certify an endpoint, agreement between starts or a valid forecast.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from autoformalism.research.staged_fit_search import Search

Point = dict[str, float] | np.ndarray
MIN_SEPARATION = 0.01
FRACTIONS = (0.5, 0.25, 0.125, 0.0625)


def _point(e: Search, v: Point) -> np.ndarray:
    """Require a finite vector for this model with the fixed values intact."""
    if isinstance(v, dict) and v.keys() != set(e.keys):
        raise ValueError("Wrong start coordinates")
    x = e.vector(v) if isinstance(v, dict) else np.asarray(v, dtype=float)
    if (
        x.shape != e.start.shape
        or not np.isfinite(x).all()
        or not np.array_equal(x[~e.free], e.start[~e.free])
    ):
        raise ValueError("Invalid or changed fixed coordinates")
    return x


def _distinct(e: Search, x: np.ndarray, y: np.ndarray) -> bool:
    """Require a material displacement in at least one free coordinate."""
    scale = np.maximum(e.units, np.maximum(abs(x), abs(y)))
    return bool(np.any(abs(x / scale - y / scale)[e.free] >= MIN_SEPARATION))


def _trials(
    e: Search,
    initial: np.ndarray,
    index: int,
    anchor: Point | None,
    avoid: Point | None,
) -> Iterator[tuple[str, float, np.ndarray]]:
    """Backtrack toward existing seeds, then a verified same-fit anchor."""
    references = {"declared": e.start}
    references.update({f"start_{i}": v for i, v in enumerate(e.starts) if i != index})
    if anchor is not None:
        references["verified"] = _point(e, anchor)
    reserved = [initial, *e.starts, *references.values()]
    if avoid is not None:
        reserved.append(_point(e, avoid))
    for label, target in references.items():
        if not _distinct(e, initial, target):
            continue
        for fraction in FRACTIONS:
            x = e.start.copy()
            x[e.free] = fraction * initial[e.free] + (1.0 - fraction) * target[e.free]
            if all(_distinct(e, x, v) for v in reserved):
                reserved.append(x)
                yield label, fraction, x


def _stats(shot: dict) -> dict:
    return {k: shot[k] for k in ("calls", "failures", "stop")}


def search(
    e: Search,
    initial: np.ndarray,
    weight: np.ndarray,
    limit: int,
    *,
    index: int,
    anchor: Point | None = None,
    avoid: Point | None = None,
    reserve: int = 0,
    soft_limit: int | None = None,
) -> dict:
    """Keep successful solves unchanged and charge any rescue to this start.

    Pass a verified parameter set from the same fitting problem as anchor
    and a previous sibling's actual replacement as avoid, when available.
    The optional reserve may be used only after a failed initial solve.
    All charges use the ordinary search unit (one residual evaluation).
    """
    if not 0 <= index < len(e.starts) or limit < 1:
        raise ValueError("Expected a registered start and positive allowance")
    if type(reserve) is not int or reserve < 0:
        raise ValueError("Expected a nonnegative integer recovery reserve")
    x = _point(e, initial)
    options = {} if soft_limit is None else {"soft_limit": soft_limit}
    first = e.search(x, weight, limit, **options)
    if first["parameters"] is not None or not e.free.any():
        return first
    limit += reserve
    ledger = {
        "original": _stats(first),
        "probes": [],
        "probe_calls": 0,
        "replacement": None,
        "restored": False,
        "restart": None,
    }
    if soft_limit is not None:
        ledger["original_progress"] = first["progress"]
    calls, failures = first["calls"], first["failures"]
    # Leave room for one residual and a full finite-difference Jacobian.
    minimum = 1 + int(e.free.sum())
    for label, fraction, trial in _trials(e, x, index, anchor, avoid):
        if limit - calls <= minimum:
            break
        # A one-call search evaluates the candidate using the unmodified
        # numerical and sampled-domain checks. Its stop is never a terminal.
        probe = e.search(trial, weight, 1)
        calls += probe["calls"]
        failures += probe["failures"]
        ledger["probe_calls"] += probe["calls"]
        ledger["probes"].append(
            {
                "toward": label,
                "fraction": fraction,
                "admissible": probe["parameters"] is not None,
                **_stats(probe),
            }
        )
        if probe["parameters"] is None:
            continue
        if soft_limit is not None:
            options["soft_limit"] = min(limit - calls, max(minimum, soft_limit - calls))
        final = e.search(trial, weight, limit - calls, **options)
        ledger.update(
            restart=_stats(final),
            replacement=probe["parameters"],
            restored=final["parameters"] is not None,
        )
        return final | {
            "calls": calls + final["calls"],
            "failures": failures + final["failures"],
            "start_recovery": ledger,
        }
    return first | {
        "calls": calls,
        "failures": failures,
        "terminal_matches": False,
        "stop": "budget" if first["stop"] == "budget" else "no_feasible_start",
        "start_recovery": ledger,
    }
