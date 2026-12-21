"""Counterfactual coverage if any three columns may mix across the full catalogue.

Only the evaluator uses the hidden rate. This neither refits nor changes a
forecast. The nonmembership certificate uses interval projection followed
by an integer test of collinearity. See PHASE_C_EXPANSION_COVERAGE.md.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import pairwise
from math import comb
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import family_space, membership, menus, panel
from .membership import Term

UNIT = 1 << 192
SLOPE = 1 << 80
MINIMUM = UNIT**2 >> 40
Point = tuple[int, int, int]


def _signature(term: Term) -> tuple:
    """Centering removes the constant and a free signed gain absorbs scale."""
    poly = term.canonical
    if not poly:
        return ()
    first = poly[min(poly)]
    return tuple(sorted((k, v / first) for k, v in poly.items()))


def catalogue(slots: dict) -> tuple[Term, ...]:
    """Relax both the evidence filter and the restriction on combining blocks."""
    curves = {
        form for clue in family_space.settings() for form in menus.geometry.fixed(clue)
    }
    items, symbolic = [], set()
    for label, forms in (
        ("wide", menus.search.families("wide", 0)),
        ("deterministic", tuple(sorted(curves))),
        ("reserve", menus.reserve_forms()),
    ):
        items.extend(menus.distinct(menus.candidates(slots, forms, label), items))
        # Independently account for every numerical duplicate and zero removal.
        for text, row in menus._ordered(slots, forms).items():
            term = Term.read({**row, "expression": text}, slots)
            symbolic.add(_signature(term))
    terms = tuple(Term.read(e.record(), slots) for e in items)
    seen = {_signature(term) for term in terms}
    if seen != symbolic - {()} or len(seen) != len(terms):
        raise ValueError("Numerical deduplication changed catalogue coverage")
    return terms


def _point(column: list) -> Point:
    """Enclose each scaled coordinate within two integer units of its center."""
    scale = 2 * max(abs(float(v.mid)) for v in column)
    if scale == 0 or len(column) != 3:
        raise ArithmeticError("Unresolved projection")
    values = []
    for v in column:
        scaled = v * UNIT / scale
        mid = int(scaled.mid)
        if abs(mid) > UNIT - 2 or not (abs(scaled - mid) <= 2):
            raise ArithmeticError("Insufficient precision for projection")
        values.append(mid)
    return tuple(values)


def exclude_triples(points: list[Point]) -> dict:
    """Certify every triple via ordered pair slopes, without a cubic loop.

    A normalized 2x2 minor has error at most 8/UNIT. With the lower
    bound on the denominator the scaled ratio has error below 2**-26.
    Thus integer floors two or more apart certify distinct real slopes.
    """
    if len(points) < 3 or any(abs(v) > UNIT - 2 for p in points for v in p):
        raise ValueError("Insufficient or unbounded projected coordinates")
    for i, (x, y, z) in enumerate(points[:-2]):
        bins = []
        for u, v, w in points[i + 1 :]:
            d = x * v - y * u
            if abs(d) < MINIMUM:
                raise ArithmeticError("Small minor. Cannot exclude this support.")
            bins.append((x * w - z * u) * SLOPE // d)
        bins.sort()
        if any(b - a < 2 for a, b in pairwise(bins)):
            raise ArithmeticError("Overlapping slopes. Membership is unresolved.")
    return {"columns": len(points), "triples_excluded": comb(len(points), 3)}


def _stage(args: tuple) -> tuple[int, dict]:
    folder, pin, i, points = args
    digest = content_hash(points)
    with _lock(folder):
        record = locks.stage(
            folder,
            "exclusion",
            content_hash([pin, i, digest]),
            partial(exclude_triples, points),
        )
    if record != {"columns": len(points), "triples_excluded": comb(len(points), 3)}:
        raise ValueError("Incorrect exclusion count")
    return i, record | {"projected_sha256": digest}


def check(
    folder: Path,
    pin: str,
    terms: tuple[Term, ...],
    laws: tuple[panel.Law, ...],
    workers: int,
    seed: int = membership.SEED,
) -> dict:
    """After eliminating affine terms and truth, independence rules out support."""
    positive, other = {}, []
    for i, law in enumerate(laws):
        identity = membership.witness(law, terms)
        if identity:
            positive[str(i)] = family_space.representation(terms, identity)
        else:
            other.append(i)
    probes = membership.Probes(7, seed)
    columns = membership.project(
        probes.affine(),
        [
            *(probes.column(t) for t in terms),
            *(probes.truth(laws[i]) for i in other),
        ],
    )
    size = len(terms)
    tag = content_hash([pin, seed, family_space.key(terms)])

    def jobs():
        for j, i in enumerate(other):
            reduced = membership.project([columns[size + j]], columns[:size])
            yield folder / f"law-{i:03d}", tag, i, [_point(v) for v in reduced]

    with ProcessPoolExecutor(max_workers=workers) as pool:
        negative = {str(i): r for i, r in pool.map(_stage, jobs())}
    if set(negative) != {str(i) for i in other}:
        raise ValueError("Incomplete nonmembership certificates")
    return {
        "columns": family_space.key(terms),
        "terms": size,
        "points": 7,
        "seed": seed,
        "included": positive,
        "excluded": negative,
    }
