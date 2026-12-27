"""Signed paths and all-walk enclosures for a hidden variational equation."""

from __future__ import annotations

from collections import deque

Signs = frozenset[int]
NEG = frozenset({-1})
POS = frozenset({1})
EMPTY = frozenset()
BOTH = POS | NEG


def signs(lo, hi=None) -> Signs:
    """Set of nonzero signs allowed by an interval."""
    if hi is None:
        hi = lo
    if not lo <= hi:
        raise ValueError("Not an interval")
    return (NEG if lo < 0 else EMPTY) | (POS if hi > 0 else EMPTY)


def name(result: Signs) -> str:
    return {BOTH: "mixed", EMPTY: "zero", POS: "positive", NEG: "negative"}[result]


def compose(*sets: Signs) -> Signs:
    """Possible nonzero signs of a product."""
    out = POS
    for s in sets:
        out = frozenset(i * j for i in out for j in s)
    return out


def propagate(d, b, c, *, simple=False) -> dict[str, str]:
    """Include every hidden walk except diagonal waiting factors.

    d[i][j] is the sign set from j to i. The diagonal is absorbed in a
    positive integrating factor. For unrestricted walks, each signed vertex
    is processed once. The optional simple-path comparator uses subsets.
    """
    n = len(d)
    if len(b) != n or len(c) != n or any(len(row) != n for row in d):
        raise ValueError("Incompatible sign graph")
    queue = deque()
    seen = set()

    def add(i, sign, mask):
        key = (i, sign, mask if simple else 0)
        if key not in seen:
            queue.append(key)
            seen.add(key)

    for i, group in enumerate(b):
        for sign in group:
            add(i, sign, 1 << i)
    result, suffix = EMPTY, EMPTY
    while queue:
        j, sign, used = queue.popleft()
        suffix |= c[j]
        result |= compose(frozenset({sign}), c[j])
        for i, row in enumerate(d):
            if i == j or (used & (1 << i)):
                continue
            for gain in row[j]:
                add(i, sign * gain, used | (1 << i))
    return {"complete": name(result), "last": name(suffix)}


def fixed(d, b, c):
    """An unsigned path, an outgoing link and a full path are distinct tests."""
    m = [[signs(x) for x in r] for r in d]
    drive, out = [signs(x) for x in b], [signs(x) for x in c]
    simple = propagate(m, drive, out, simple=True)
    return {
        "path": "zero" if simple["complete"] == "zero" else "nonzero",
        "last": simple["last"],
        "simple": simple["complete"],
        "walks": propagate(m, drive, out)["complete"],
    }
