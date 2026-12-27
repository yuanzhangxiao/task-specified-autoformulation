"""Commit predictions on a separate panel without accessing its answers."""

from __future__ import annotations

import argparse
from fractions import Fraction as Q
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import certificates, linear, walks

PLAN = ids.PROJECT / "docs/PHASE_C_MECHANISM_EFFECTS_PLAN.md"


def coordinates(d, b, c):
    """Reflect every hidden axis, then apply an invertible triangular shear."""
    a = [[Q(x) for x in row] for row in d]
    v, w = [-Q(x) for x in b], [-Q(x) for x in c]
    # w_i = z_i + 2 z_{i-1} (successive transformations).
    for i in range(1, len(v)):
        j = i - 1
        a[i] = [x + 2 * y for x, y in zip(a[i], a[j], strict=True)]
        for row in a:
            row[j] -= 2 * row[i]
        v[i] += 2 * v[j]
        w[j] -= 2 * w[i]
    return a, v, w


def one(d, b, c):
    proof = linear.analyze(d, b, c)
    alternate = coordinates(d, b, c)
    if linear.analyze(*alternate) != proof:
        raise ArithmeticError("Coordinate change altered a scalar certificate")
    initial = walks.name(walks.signs(Q(proof["moments"][0])))
    return {
        "certificate": proof,
        "point": initial,
        "graph": walks.fixed(d, b, c),
        "transformed_graph": walks.fixed(*alternate),
    }


def panel(src: Path, pin: str, folder: Path):
    """Cache per-case results under the exact source and panel identities."""
    packet = ids.read(src, pin)
    ids.exact(packet, {ids.DIGEST, "cases"})
    records = packet["cases"]
    if not isinstance(records, list) or not 0 < len(records) <= 1024:
        raise ValueError("Invalid control roster")
    plan = ids.write(
        folder / "control_plan.json",
        {
            "design": ids.sha(PLAN),
            "inputs": pin,
            "source": {
                p.name: ids.sha(p)
                for p in map(
                    Path,
                    (__file__, linear.__file__, certificates.__file__, walks.__file__),
                )
            },
        },
    )[ids.DIGEST]
    choices = {}
    for r in records:
        ids.exact(r, {"id", "D", "b", "c"})
        key = r["id"]
        if not isinstance(key, str) or not 0 < len(key) <= 100 or key in choices:
            raise ValueError("Control must have a unique identifier")
        path = folder / "proofs" / (ids.content_hash(r) + ".json")
        value = one(r["D"], r["b"], r["c"])
        choices[key] = ids.write(path, {"plan": plan, "case": key, **value})
    return ids.write(
        folder / "predictions.json",
        {"inputs": pin, "plan": plan, "choices": choices},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("pin")
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    print(panel(a.input, a.pin, a.folder)[ids.DIGEST])
