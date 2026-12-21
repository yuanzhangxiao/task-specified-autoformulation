"""Form budgeted portfolios without access to losses or an evaluation law."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
from math import comb

import numpy as np

from scripts.curve_families import arity, grammar, search, subsets
from scripts.interaction_evidence import geometry

WIDTH = 6
BUDGETS = (2, 4, 8, 32)
METHODS = ("deterministic", "20b", "combined")


def cost(columns: int) -> int:
    return sum(comb(columns, k) for k in range(subsets.LIMIT + 1))


def charge(common: int, blocks: int) -> int:
    """Count the shared search only once for a standalone policy."""
    return cost(common) + blocks * (cost(common + WIDTH) - cost(common))


def reserve_forms() -> tuple[str, ...]:
    """Cross simple functions, then go one composition deeper in the same grammar."""
    operators = ("sin({})", "tanh({})", "sigmoid({})", "exp(-({})**2)")
    atoms = ("{}", "({})**2", "({})**3", *operators)
    levels = []
    for op in ("*", "+", "-"):
        for i, x in enumerate(atoms):
            for j, y in enumerate(atoms):
                if i > j and op != "-":
                    continue
                pair = x.format("X") + op + y.format("Y")
                if op == "*":
                    levels.append(pair)
                for curve in operators:
                    expr = curve.format(pair)
                    try:
                        grammar.compile_shape(expr)
                    except ValueError:
                        continue
                    levels.append(expr)
    return tuple(levels)


def _ordered(slots: dict, shapes: tuple[str, ...]) -> dict:
    """Take turns across shape slots at each binding rank, varying inputs first."""
    columns = []
    for shape in shapes:
        options = search.menu(slots, (shape,))

        def order(item):
            meta = item[1]
            ids = meta["arguments"]
            # Prefer different arguments, then scale, then declared source order.
            return len(set(ids)) < len(ids), meta["scale"]

        columns.append(sorted(options.items(), key=order))
    data = {}
    for group in zip_longest(*columns):
        for item in group:
            if item is not None:
                data.setdefault(*item)
    return data


@dataclass(frozen=True)
class Entry:
    expression: str
    meta: dict
    source: str
    vector: np.ndarray

    def record(self) -> dict:
        return self.meta | {"source": self.source, "expression": self.expression}


def candidates(slots: dict, shapes: tuple[str, ...], source: str) -> list[Entry]:
    """Probe only the bounded analytic shapes, never any event or response."""
    data = _ordered(slots, shapes)
    if not data:
        return []
    values = arity._probes(list(slots), list(data.values()))
    return [
        Entry(text, meta, source, v / np.linalg.norm(v))
        for (text, meta), v in zip(data.items(), values, strict=True)
        if np.linalg.norm(v) > 1e-12
    ]


def distinct(
    entries: list[Entry], used: list[Entry], size: int | None = None
) -> list[Entry]:
    """Remove numerical aliases up to a fitted gain on independent probe points."""
    if not entries:
        return []
    prior = np.empty((len(used) + len(entries), entries[0].vector.size))
    for j, entry in enumerate(used):
        prior[j] = entry.vector
    keep = []
    for item in entries:
        n = len(used) + len(keep)
        # Compare normalized vectors directly near a perfect correlation.
        dot = prior[:n] @ item.vector
        near = np.flatnonzero(np.abs(dot) > 1 - 1e-9)
        if any(
            np.linalg.norm(prior[i] - np.sign(dot[i]) * item.vector) <= 1e-10
            for i in near
        ):
            continue
        prior[n] = item.vector
        keep.append(item)
        if len(keep) == size:
            break
    return keep


def reserve(slots: dict, wide: list[Entry], size: int) -> list[Entry]:
    """Grow a fixed reserve independently of the study cases or either source."""
    pool = []
    forms = reserve_forms()
    for start in range(0, len(forms), 12):
        batch = candidates(slots, forms[start : start + 12], "reserve")
        pool += distinct(batch, wide + pool, size - len(pool))
        if len(pool) >= size:
            return pool
    raise ValueError("Reserve exhausted. Cannot match search budgets.")


def portfolio(
    slots: dict, clue: dict, proposed: list[str], *, blocks: int = BUDGETS[0]
) -> dict[str, list[dict]]:
    """Return one common library and three independent allocations of new terms."""
    if len(slots) < 2 or blocks not in BUDGETS or len(proposed) > len(grammar.SLOTS):
        raise ValueError("Invalid slots, proposals or block count")
    wide = distinct(candidates(slots, search.families("wide", 0), "wide"), [])
    d = candidates(slots, tuple(geometry.fixed(clue)), "deterministic")
    llm = candidates(slots, tuple(proposed), "20b")
    spare = reserve(slots, wide, WIDTH * blocks)
    # Selection in one standalone arm never uses ideas from the competing arm.
    deterministic = distinct(d + spare, wide, WIDTH * blocks)
    guided = distinct(llm + spare, wide, 2 * WIDTH)
    first = guided[:WIDTH]
    combined = first + distinct(d + spare, wide + first, WIDTH)
    pools = dict(
        zip(("wide", *METHODS), [wide, deterministic, guided, combined], strict=True)
    )
    if any(
        len(pools[k]) != WIDTH * (blocks if k == "deterministic" else 2)
        for k in METHODS
    ):
        raise ValueError("Insufficient distinct bindings")
    return {k: [entry.record() for entry in v] for k, v in pools.items()}
