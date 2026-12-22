"""Freeze argument assignments independently of nonlinear optimization."""

from __future__ import annotations

from time import process_time

import numpy as np

from scripts.open_expansion import formula

from . import operations, screen

PRESET = ("sin(T)", "tanh(T)", "exp(-T**2)")
LIBRARY = tuple(sorted({*PRESET, *(f"{k}(T)" for k in formula.UNARY)}))
NULLS = ("permuted_1", "permuted_2", "permuted_3")
POLICIES = (
    "preset_shape",
    "preset_fixed",
    "lm_shape",
    "lm_fixed",
    "lm_random",
    "combined",
    "library_shape",
    "library_combined",
    *NULLS,
)
BASE = "starting"


def permute(size: int, block_size: int, seed: int) -> list[int]:
    """Move every packet to a different block, without changing its frequency."""
    n, remainder = divmod(size, block_size)
    if n < 2 or remainder:
        raise ValueError("At least two complete blocks required")
    rng = np.random.default_rng(seed)
    while True:
        blocks = rng.permutation(n)
        if not np.any(blocks == np.arange(n)):
            break
    return [
        int(b * block_size + j) for b in blocks for j in rng.permutation(block_size)
    ]


def summarize(bank: screen.Bank, proposal: str) -> dict:
    """Expose parse failures without inventing a replacement operation."""
    start = process_time()
    try:
        result = bank.rank(proposal)
    except formula.Unsupported:
        result = {"operation": None, "status": "unknown_operation", "ranking": []}
    except ValueError:
        result = {"operation": None, "status": "invalid_operation", "ranking": []}
    else:
        result["status"] = "ranked" if result["resolved"] else "uninformative"
    return result | {"seconds": process_time() - start}


def _offers(row: dict, strategy: str, rng: np.random.Generator) -> list[dict]:
    """Two ordered candidates. Keep unusable slots in the denominators."""
    index = {item["template"]: item for item in row["ranking"]}
    legal = [key for key in screen.TEMPLATES if key in index]
    if strategy == "shape" and row["status"] == "ranked":
        choices = [t for t in index if index[t]["score"] is not None]
        choices += [t for t in screen.FIXED if t in index and t not in choices]
    elif strategy == "random" and len(legal) > 1:
        choices = rng.choice(legal, size=2, replace=False).tolist()
    elif strategy in ("shape", "random", "fixed"):
        choices = [v for v in screen.FIXED if v in index]
    else:
        raise ValueError("Unknown argument selection strategy")
    offered = []
    for arg in [*choices, None, None][:2]:
        offered.append(
            {
                "template": arg,
                "family": operations.bind(row["operation"], arg) if arg else None,
                "status": row["status"],
            }
        )
    return offered


def as_three(ops: list[str]) -> list[str]:
    """Charge three missing operations to an invalid provider packet."""
    if len(ops) not in (0, 3):
        raise ValueError("Expected a complete operation request")
    return ops or [""] * 3


def library(roster: dict) -> list[dict]:
    """Promote six distinct operations by their strongest available probes."""
    candidates = []
    for op in LIBRARY:
        row = roster[op]
        if row["status"] == "ranked":
            chosen = row["ranking"][0]
            arg = chosen["template"]
            candidates.append((round(chosen["score"], 12), op, arg))
    ranked = sorted(candidates, key=lambda item: (-item[0], item[1]))
    if len(ranked) < 6:
        used = {v[1] for v in ranked}
        ranked.extend((0.0, k, screen.SUM) for k in LIBRARY if k not in used)
    return [
        {
            "template": arg,
            "proposal": op,
            "source": "library",
            "family": operations.bind(op, arg),
            "status": roster[op]["status"],
        }
        for _, op, arg in ranked[:6]
    ]


def assign(info: dict, packets: dict[str, dict[str, list[str]]], seed: int) -> dict:
    """Persist full rankings and every control assignment before fitting."""
    start = process_time()
    pair = tuple(info["evidence"]["argument_order"])
    bank = screen.Bank.make(screen.from_box(info["box"]), pair)
    overhead = process_time() - start
    cache = {op: summarize(bank, op) for op in LIBRARY}
    top = library(cache)
    draws = {}
    for j, providers in packets.items():
        if set(providers) != {"lm", *NULLS}:
            raise ValueError("Unmatched provider packets")
        sources = {
            "preset": list(PRESET),
            **{k: as_three(ops) for k, ops in providers.items()},
        }
        rng = np.random.default_rng([seed, int(j)])
        arms = {}
        for origin, ops in sources.items():
            for op in ops:
                if op not in cache:
                    cache[op] = summarize(bank, op)
            modes = ["shape"]
            if origin == "lm":
                modes += ["fixed", "random"]
            elif origin == "preset":
                modes += ["fixed"]
            for mode in modes:
                tags = []
                for op in ops:
                    tags.append(
                        [
                            v | {"proposal": op, "source": origin}
                            for v in _offers(cache[op], mode, rng)
                        ]
                    )
                name = origin if origin in NULLS else origin + "_" + mode
                arms[name] = [slot for half in zip(*tags, strict=True) for slot in half]
        arms["combined"] = arms["preset_shape"][:3] + arms["lm_shape"][:3]
        arms["library_shape"] = top
        arms["library_combined"] = top[:3] + arms["lm_shape"][:3]
        if set(arms) != set(POLICIES) or any(len(v) != 6 for v in arms.values()):
            raise ValueError("Incomplete matched candidate menu")
        draws[j] = arms
    return {
        "bank_seconds": overhead,
        "draws": draws,
        "rankings": cache,
        "pair": list(pair),
    }
