"""Enumerate the original deterministic rule before reading any fitted scores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from scripts.interaction_evidence import geometry

from . import breadth, membership, menus, panel
from .membership import Term

BUDGETS = ("primary", "wider")
Block = tuple[Term, ...]
PROBES = 60


@dataclass
class Design:
    common: Block
    blocks: dict[str, set[Block]]

    @property
    def unique(self) -> list[Block]:
        return sorted(set.union(*self.blocks.values()), key=key)


def key(block: Block) -> tuple:
    return tuple((t.family, t.scale, t.arguments) for t in block)


def settings() -> list[dict]:
    """Enumerate all outputs of the direction diagnostic, including fallback."""
    variants = {}
    for angle in np.arange(geometry.ANGLES) * np.pi / geometry.ANGLES:
        axis = np.array([np.cos(angle), np.sin(angle)])
        axis /= np.max(np.abs(axis))
        if axis[0] < -1e-10:
            axis = -axis
        clue = {
            "status": "estimated",
            "one_direction": 1.0,
            "direction": np.round(axis, 4).tolist(),
        }
        variants[tuple(geometry.fixed(clue))] = clue
    variants[tuple(geometry.fixed({}))] = {}
    return list(variants.values())


def groups(records: list[dict], slots: dict) -> list[Block]:
    """Keep literal block boundaries. Terms in distinct blocks cannot co-occur."""
    if not records or len(records) % menus.WIDTH:
        raise ValueError("Incomplete block")
    terms = tuple(Term.read(v, slots) for v in records)
    return [terms[i : i + menus.WIDTH] for i in range(0, len(terms), menus.WIDTH)]


def enumerate_blocks(slots: dict) -> Design:
    """Use the original search allocators for each possible estimate."""
    if len(slots) != 2 or any(
        (r["center"], r["scale"]) != (0, 1)
        or r["text"] != f"tanh(({name}-(0.0))/(1.0))"
        for name, r in slots.items()
    ):
        raise ValueError("Unsupported input transformation for this audit")
    wide = menus.distinct(
        menus.candidates(slots, menus.search.families("wide", 0), "wide"), []
    )
    pool = menus.reserve(slots, wide, menus.WIDTH * (2 * breadth.SHARED + 2))
    common = tuple(Term.read(t.record(), slots) for t in wide)
    blocks = {budget: set() for budget in BUDGETS}
    for clue in settings():
        options = menus.portfolio(slots, clue, [])
        if [x.record() for x in wide] != options["wide"]:
            raise ValueError("Different common terms")
        blocks["primary"].update(groups(options["deterministic"], slots))
        menu = breadth.blocks(slots, clue, [], wide, pool, breadth.SHARED)
        terms = pool[: menus.WIDTH * breadth.SHARED] + menu["deterministic"]
        blocks["wider"].update(groups([t.record() for t in terms], slots))
    return Design(common, blocks)


def representation(
    terms: Sequence[Term], identity: list[tuple[int, Fraction]]
) -> list[dict]:
    """Report the coefficient of each uncentered term relative to the planted gain."""
    return [
        {
            "term": terms[i].family,
            "scale": terms[i].scale,
            "bindings": list(terms[i].arguments),
            "coefficient": str(coef),
        }
        for i, coef in identity
    ]


def check_blocks(
    design: Design, laws: Sequence[panel.Law], seed: int = membership.SEED
) -> dict:
    """Make a complete matrix of consistent inclusions and exclusions."""
    blocks = design.unique
    probes = membership.Probes(PROBES, seed)
    answers = membership.certify(probes, design.common, blocks, laws)
    return {
        "affine": ["intercept", "input 1", "input 2"],
        "common": key(design.common),
        "points": PROBES,
        "digits": membership.PRECISION,
        "seed": seed,
        "total_checks": len(blocks) * len(laws),
        "blocks": [
            {
                "terms": key(block),
                "budgets": [k for k in BUDGETS if block in design.blocks[k]],
                "included": {
                    str(i): representation((*design.common, *block), result)
                    for i, result in enumerate(row)
                    if result
                },
            }
            for block, row in zip(blocks, answers, strict=True)
        ],
    }
