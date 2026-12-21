"""Blind, time-accounted family search for signed scalar affine parents."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb, isfinite
from time import process_time

import numpy as np

from scripts.curve_families import search, subsets
from scripts.equal_expansion import fit, menus

from . import design, profile, proposals

WIDTH = 6
BLOCKS = 25
PRIMARY = ("deterministic", "20b", "combined")
SOURCES = ("deterministic", "20b")


@lru_cache(maxsize=32)
def wide(pair: tuple[str, str]) -> tuple[dict, ...]:
    """Reuse the prior common columns. Slot identities are independent of spelling."""
    abstract = {"p": {"text": "p"}, "q": {"text": "q"}}
    binding = dict(zip(abstract, pair, strict=True))
    entries = menus.distinct(
        menus.candidates(abstract, search.families("wide", 0), "wide"), []
    )
    items = []
    for entry in entries:
        args = [binding[key] for key in entry.meta["arguments"]]
        items.append(
            {
                "family": entry.meta["family"],
                "arguments": [args[0], args[-1]],
                "theta": [],
                "scales": [float(entry.meta["scale"])] * 2,
                "source": "wide",
            }
        )
    if len(items) != 48:
        raise ValueError("Common library changed")
    return tuple(items)


@dataclass(frozen=True)
class Training:
    problem: profile.Problem
    pair: tuple[str, str]
    axis: tuple[float, float]
    starter: np.ndarray

    @classmethod
    def make(cls, info: dict) -> Training:
        box, e = info["box"], info["evidence"]
        case = box["case"]
        names = tuple(case["contract"]["external_inputs"])
        pair = tuple(e["argument_order"])
        if len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= set(names):
            raise ValueError("Bad driver selection")
        axis = tuple(e["dependency_clues"].get("direction", [1.0, 1.0]))
        if len(axis) != 2 or not all(isfinite(x) and abs(x) <= 1 for x in axis):
            raise ValueError("Invalid direction")
        d = design.build(case["rows"], names, box["slots"], box["decay"], box["scale"])
        p = profile.Problem.make(d, case["rows"], case["target"])
        columns = np.column_stack([d.column(r) for r in wide(pair)])
        return cls(p, pair, axis, columns * d.weights[:, None])


def roster(
    method: str, forms: list[str], block: int = 0
) -> list[tuple[str, str, bool]]:
    """Return source, expression and whether to exchange X,Y in six positions."""
    if (
        method not in PRIMARY
        or not 0 <= block < BLOCKS
        or (block and method != "deterministic")
    ):
        raise ValueError("Unknown search budget")
    if method == "deterministic":
        items = proposals.deterministic()[block * WIDTH : (block + 1) * WIDTH]
        return [("deterministic", t, False) for t in items]
    if len(forms) not in (0, 3):
        raise ValueError("Require a complete proposal packet or a missing response")
    given = forms or [""] * 3
    first = [("20b", t, False) for t in given]
    if method == "combined":
        return roster("deterministic", [])[:3] + first
    return first + [("20b", t, True) for t in given]


def run_block(train: Training, method: str, forms: list[str], block: int = 0) -> dict:
    """Each result carries a measured standalone CPU time and all offered profiles."""
    start = process_time()
    fits = []
    for src, text, swap in roster(method, forms, block):
        pair = train.pair[::-1] if swap else train.pair
        axis = train.axis[::-1] if swap else train.axis
        fits.append(profile.optimize(train.problem, text, pair, axis, src))
    result = joint(train, fits)
    return result | {"cpu": process_time() - start, "block": block, "method": method}


def _direct(a: np.ndarray, target: np.ndarray, fixed: int, key: tuple) -> float:
    """Recompute a support on original rows if projection loses precision."""
    x = a[:, [*range(fixed), *(fixed + j for j in key)]]
    norm = np.linalg.norm(x, axis=0)
    norm = np.where(norm > 0, norm, 1.0)
    beta = np.linalg.lstsq(x / norm, target, rcond=subsets.RCOND)[0] / norm
    err = x @ beta - target
    return float(err @ err)


def joint(train: Training, fits: list[dict]) -> dict:
    """Exhaustive joint refit, plus a replay masking unfamiliar operations."""
    p = train.problem
    offered = [r for r in fits if r["status"] == "fitted"]
    terms = [*wide(train.pair), *offered]
    a = np.column_stack(
        [
            p.matrix,
            train.starter,
            *(p.design.weights * p.design.column(t) for t in offered),
        ]
    )
    fixed = p.matrix.shape[1]
    ids = tuple(range(len(terms)))
    losses = subsets.losses(a, p.target, fixed, {"all": ids})
    if len(losses) != sum(comb(len(terms), j) for j in range(4)):
        raise ArithmeticError("Unexpected subset count")

    def best(allowed):
        key = fit.winner(losses, allowed)
        beta = subsets.coefficients(a, p.target, fixed, key, losses[key])
        return {"terms": [terms[j] for j in key], "beta": beta, "loss": losses[key]}

    old = tuple(i for i, k in enumerate(terms) if k.get("old_operations", True))

    def select():
        winner = best(ids)
        result = {"winner": winner, "offers": fits, "subsets": len(losses)}
        result["old"] = winner if old == ids else best(old)
        if all(t["source"] == "deterministic" for t in fits):
            result["common"] = best(tuple(range(len(wide(train.pair)))))
        return result

    try:
        return select() | {"direct_recheck": False}
    except ArithmeticError:
        # Retain the original supports, cap and tie rule. Charge the extra CPU.
        losses = {k: _direct(a, p.target, fixed, k) for k in losses}
        return select() | {"direct_recheck": True}


def best_index(blocks: list[dict]) -> int:
    """Keep the first block in the training tie band. No forecast is consulted."""
    scores = [b["winner"]["loss"] for b in blocks]
    if not scores or min(scores) < 0 or not np.isfinite(scores).all():
        raise ValueError("Invalid training score")
    return next(i for i, s in enumerate(scores) if s <= min(scores) + subsets.TIE)


def compare(
    deterministic: list[dict], lm: dict, combined: dict, seconds: float
) -> dict:
    """Compare the fixed block, measured service allowance and complete ceiling."""
    if (
        len(deterministic) != BLOCKS
        or [r["block"] for r in deterministic] != list(range(BLOCKS))
        or not all(r["method"] == "deterministic" for r in deterministic)
        or lm["method"] != "20b"
        or combined["method"] != "combined"
    ):
        raise ValueError("Unexpected policy or prefix order")
    charges = [r["cpu"] for r in (*deterministic, lm, combined)]
    if not all(isfinite(t) and t >= 0 for t in [*charges, seconds]):
        raise ValueError("Expected nonnegative service and CPU times")
    cpu = np.cumsum(charges[:BLOCKS])
    allowance = max(cpu[0], lm["cpu"], combined["cpu"]) + seconds
    count = int(np.searchsorted(cpu, allowance, side="right"))
    index = best_index(deterministic[:count])
    top = best_index(deterministic)
    return {
        "index": index,
        "blocks": count,
        "full_index": top,
        "allowance": float(allowance),
        "cpu_used": float(cpu[count - 1]),
        "models": {
            "common": deterministic[0]["common"],
            "deterministic": deterministic[0]["winner"],
            "20b": lm["winner"],
            "combined": combined["winner"],
            "20b_old": lm["old"],
            "combined_old": combined["old"],
            "time": deterministic[index]["winner"],
            "full": deterministic[top]["winner"],
        },
    }
