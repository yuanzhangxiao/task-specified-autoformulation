"""Build the first pool without fitted parents, labels or a benchmark registry."""

from __future__ import annotations

from dataclasses import asdict

from scripts.feedback_paths import graph, nominate
from scripts.graph_release import locks
from scripts.joint_construction import search
from scripts.verification_feedback import library

from .inputs import Problem


def coupled(problem: Problem, descriptors: list[dict]) -> tuple[dict, dict, dict]:
    """Keep positions fixed. A malformed hypothesis cannot displace a generic slot."""
    brief = problem.data.brief
    positions = {}
    declined = {}
    for i, label in enumerate((*nominate.FILTERS[:4], *nominate.COUPLED)):
        try:
            model = nominate.construct(brief, descriptors, label)
        except ValueError as exc:
            declined[label] = str(exc)
            continue
        index = i if i < 4 else i - 4 + len(nominate.FILTERS)
        positions[i] = (
            f"r{2 * index:02}",
            f"r{2 * index + 1:02}",
            label,
            model,
            "algorithm",
        )
    seen = {pos[3].key for pos in positions.values()}
    decisions = []
    seeds = {}
    for item in problem.records:
        seed = item["seed"]
        check = {k: item[k] for k in ("seed", "request", "status")}
        decisions.append(check)
        if item["status"] != "parsed":
            continue
        try:
            m = graph.from_sketch(brief, item["answer"])
        except ValueError as exc:
            check.update(status="rejected", reason=str(exc))
            continue
        check["graph"] = m.key
        if m.key in seen:
            check["status"] = "duplicate"
            continue
        seen.add(m.key)
        i = 6 + len(seeds)
        key = f"q{seed}-0"
        check.update(
            status="invited", displaced=list(positions[i][:2]) if i in positions else []
        )
        positions[i] = (key, f"q{seed}-1", str(seed), m, "qwen")
        seeds[key] = m
    slots = {
        key: nominate.Option(row[2], row[3], start, row[4])
        for _, row in sorted(positions.items())
        for start, key in enumerate(row[:2])
    }
    return slots, seeds, {"invalid": declined, "sketches": decisions}


def nominate_all(problem: Problem) -> dict:
    """Use increments to order sources and the reading to plan mechanisms."""
    t = problem.data
    ds = nominate.preferences(t.brief, t.data, None)
    slots, seeds, screen = coupled(problem, ds)
    hints = [asdict(q) for q in library.Task.make(t, problem.context.program).hints]
    try:
        joint, proof = search.nomination(t.brief, ds, hints, seeds, t.rows, clean=True)
    except ValueError as exc:
        if str(exc) != "No candidate survived structural screening":
            raise
        joint, proof = {}, {"abstention": str(exc)}
    if len(slots) > 20 or len(joint) > 20 or slots.keys() & joint.keys():
        raise ValueError("Unexpected construction budget or slot collision")
    return locks.plain(
        {
            "descriptors": ds,
            "hints": hints,
            "positional": screen,
            "joint": proof,
            "slots": {k: asdict(v) for k, v in (slots | joint).items()},
        }
    )
