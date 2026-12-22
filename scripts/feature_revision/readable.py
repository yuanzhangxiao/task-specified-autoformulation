"""Shorten a printed equation by naming exact repeats. No expression is executed."""

from __future__ import annotations

import re
from collections import Counter

_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*$")
_PART = re.compile(r"\bshared[0-9]+\b")


def _phrases(rhs: str):
    """Balanced groups, including a function name when part of the group."""
    stack = []
    for pos, char in enumerate(rhs):
        if char == "(":
            start = max(pos - 120, 0)
            name = _WORD.search(rhs[start:pos])
            stack.append(start + name.start() if name else pos)
        elif char == ")":
            if not stack:
                raise ValueError("Unbalanced displayed equation")
            yield rhs[stack.pop() : pos + 1]
    if stack:
        raise ValueError("Unbalanced displayed equation")


def shorten(equations: dict) -> dict:
    """Identify repeated arithmetic while keeping every constant at full precision.

    Only the printed right sides are changed. Each substitution is reversible,
    including parentheses and the original order of floating-point operations.
    """
    lines = equations["dynamics"] + equations["outputs"]
    n = len(equations["dynamics"])
    parts = [line.partition(" = ") for line in lines]
    if any(not sep or not rhs for _, sep, rhs in parts):
        raise ValueError("Missing displayed formula")
    if any(_PART.search(s) for s in [*lines, *equations.get("edits", [])]):
        return {}
    values = [s for _, _, s in parts]
    names = []
    for i in range(1, 65):
        label = f"shared{i}"
        counts = Counter(s for rhs in values for s in _phrases(rhs) if len(s) >= 24)
        offers = {
            s: (len(s) - len(label)) * k - len(label) - 3 - len(s)
            for s, k in counts.items()
            if k >= 2
        }
        if not offers:
            break
        chosen = max(offers, key=offers.get)
        if offers[chosen] <= 0:
            break
        # Avoid a suffix of a different function name, or its argument list.
        pat = re.compile(r"(?<![A-Za-z_0-9])" + re.escape(chosen))
        nxt = [pat.sub(label, rhs) for rhs in values]
        if sum(v.count(label) for v in nxt) < 2:
            break
        values = nxt
        names.append((label, chosen))
    if not names:
        return {}
    replay = values
    for label, formula in reversed(names):
        replay = [rhs.replace(label, formula) for rhs in replay]
    if replay != [s for _, _, s in parts]:
        raise ValueError("Display substitutions changed the equation")
    new = [k + sep + val for (k, sep, _), val in zip(parts, values, strict=True)]
    return {
        "shared": [f"{k} = {v}" for k, v in names],
        "dynamics": new[:n],
        "outputs": new[n:],
    }
