"""A matched intervention on revision proposals, blind to the cited predicates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from itertools import product

from scripts.flow_verifier import language
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier.training import Training
from scripts.verification_feedback import invitations, library, priority


def hypotheses(u: tuple[str, ...], y: tuple[str, ...]) -> list[language.Claim]:
    """Enumerate legal single predicates independently of any formal reading."""
    out = []
    for args in product(
        sorted(language.PROPERTIES),
        (*u, *y),
        y,
        ("none", "internal", *y),
        ("required", "forbidden"),
    ):
        try:
            claim = language.Claim(*args)
            claim.bind(u, y)
        except ValueError:
            continue
        out.append(claim)
    return out


def union(menus: Iterable[dict]) -> dict:
    """Remove all claim-specific penalties and take one offer per structure."""
    options, provenance = {}, []
    basis = None
    for table in menus:
        if basis is None:
            basis = table["basis"]
        if (
            basis != table["basis"]
            or len(table["claims"]) > 1
            or basis in table["options"]
        ):
            raise ValueError("Need single-hypothesis menus for the same parent")
        provenance.append(
            {
                "hypotheses": table["claims"],
                "counts": table["counts"],
                "dropped": table["dropped"],
                "eligible": len(table["options"]),
                "digest": ids.content_hash(table),
            }
        )
        for key, raw in table["options"].items():
            row = raw | {"miss": []}
            if row["key"] != key:
                raise ValueError("Incorrect proposal identity")
            if key not in options or _order(row) < _order(options[key]):
                options[key] = row
    if not provenance:
        raise ValueError("Missing menus")
    return {
        "basis": basis,
        "options": options,
        "claims": [],
        "generation": sorted(provenance, key=lambda x: x["digest"]),
    }


def _order(row: dict) -> tuple:
    return priority.base_key(row), ids.content_hash(row)


def generate(
    t: Training, model: dict, theta: list[float], *, reverse: bool = False
) -> dict:
    """Keep coarse path roles, the public training rows and fitted parent only."""
    clean = replace(t, brief=replace(t.brief, text=""))
    trial = {"option": {"model": model}, "result": {"theta": theta}}
    b = clean.brief
    programs = [language.Program(())]
    programs.extend(
        language.Program((language.Line("hypothesis", (claim,), (), False),))
        for claim in hypotheses(b.u, b.y)
    )
    menu = union(
        library.options(library.Task.make(clean, program), trial)
        for program in (reversed(programs) if reverse else programs)
    )
    n = priority.WAVES * priority.WIDTH
    picks = priority.choose(menu, set(), n)
    fills = invitations.continuation(clean, trial)
    selected = [("root", p) for p in picks]
    slots = {}
    for start in range(0, n, priority.WIDTH):
        slots.update(
            invitations.slots(
                clean, selected[start : start + priority.WIDTH], start, fills
            )
        )
    if len(slots) != 2 * n:
        raise ValueError("Unmatched start budget")
    return {"catalog": menu, "slots": slots}
