"""Compare operation sources at an identical training-only equation decision."""

from __future__ import annotations

from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api
from scripts import prompt_20b_worker as worker
from scripts.coupled_revision import dispatch, protocol, rank, records
from scripts.curve_families.grammar import SLOTS
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.interaction_evidence import stage

from . import design, sites

KEY = ids.DIGEST


def requests(root: Path, method: dict) -> tuple[dict, dict]:
    """Require the physical call log and the exact schema-bound logical replies."""
    idx = stage.read(root, design.sources("sites"))
    pin = sealed_read(root / "plan.json")
    if pin["config"] != design.experiment(method, "single-site-comparison"):
        raise ValueError("Different parent or training pool")
    calls = api._load(root / "20b")["requests"]
    mapping = dispatch.compact(root)
    receipt = dispatch.restore(root)
    data, status = api._collect(root / "20b")
    jobs = {}
    for label, row in idx["tasks"].items():
        name, which = row["name"], row["round"]
        if (
            name not in method["tasks"]
            or which not in (0, 1)
            or which in jobs.setdefault(name, {})
            or label != row["label"]
        ):
            raise ValueError("Unexpected or duplicate expansion site")
        # Invalid model answers receive no replacements. Unexecuted requests block.
        if status[label]["status"] in {"pending", "reserved"}:
            raise ValueError("Missing transport record")
        suggestions = [data[label][k] for k in SLOTS] if label in data else []
        jobs[name][which] = {
            **row,
            "physical": mapping["aliases"][label],
            "response": receipt["receipts"][label],
            "status": status[label]["status"],
            "suggestions": suggestions,
            "ordered_request": api._ordered_hash(calls[label]),
        }
    return jobs, {
        "receipt": receipt[KEY],
        "index": idx[KEY],
        "mapping": mapping[KEY],
        "physical": len(receipt["physical"]),
        "logical": len(idx["tasks"]),
    }


def _verify(row: dict, packet: dict, inc: dict, why: dict, ranking: str) -> None:
    """Recreate the same field order used at generation, before considering any term."""
    # sites._one checkpoints the packet through locks.stage before transport.
    # Its schema has therefore already been sorted, even on the first attempt.
    body = locks.plain(worker.request(row["label"], **locks.plain(packet)))
    if (
        row["packet"] != content_hash(packet)
        or row["anchor"] != content_hash(inc)
        or row["ordered_request"] != api._ordered_hash(body)
        or row["screen"] != ranking
        or row["ask"] != why["ask"]
    ):
        raise ValueError("Different training evidence, anchor or request")


def align(choices: list, *references: list) -> list:
    """Place shared terms first. Leave unused starts empty, even between two fits."""
    if any(len(x) > 3 for x in (choices, *references)):
        raise ValueError("Only three equation opportunities per decision")
    slots = [None] * 3
    remaining = list(choices)
    for reference in references:
        for i, card in enumerate(reference):
            if card is not None and slots[i] is None and card in remaining:
                slots[i] = card
                remaining.remove(card)
    for card in remaining:
        slots[slots.index(None)] = card
    return slots


def allocate(pool: list, diagnostics: list) -> dict:
    """A repeated library suggestion remains available in the proposer-only arm."""
    suggested = {
        d["operation"]
        for d in diagnostics
        if d["source"] == "20b"
        and "operation" in d
        and d["status"] != "invalid_operation"
    }
    original = rank.allocate(pool, include_lm=False)
    union = rank.match(rank.allocate(pool, include_lm=True), original)
    own = rank.allocate(
        [x for x in pool if x.term["operation"] in suggested], include_lm=True
    )
    return locks.plain(
        {
            "bank": protocol.cards({"bank": original}, "bank"),
            "combined": union,
            "20b": align(own, original, union),
            "diagnostics": [d for d in diagnostics if d["source"] == "20b"],
            "active": len(
                {q.term["operation"] for q in pool if q.term["operation"] in suggested}
            ),
            "novel": len(
                {q.term["operation"] for q in pool if q.term["source"] == "20b"}
            ),
        }
    )


def menu(study, grid: dict, inc: dict, earlier: list, row: dict, ranking: dict) -> dict:
    """Reproduce the full initial shortlist exactly from public training evidence."""
    site, why, refit = sites.locate(study, grid, inc)
    if site is None:
        raise ValueError("Question no longer locates an equation")
    old = ranking["value"]
    records.same(why, old["activation"], "Changed placement evidence")
    records.same(refit, old["refit"], "Changed local coefficient ranking")
    _verify(row, sites.packet(study, site, earlier, inc), inc, why, ranking[KEY])
    pool, diagnostics = rank.pool(site, earlier, row["suggestions"])
    options = allocate(pool, diagnostics)
    records.same(
        options["bank"], protocol.cards(old, "bank"), "Bank shortlist did not reproduce"
    )
    return options | {
        "label": row["label"],
        "ask": row["ask"],
        "status": row["status"],
        "physical": row["physical"],
        "response": row["response"],
        "refit": refit,
        "activation": why,
        "costs": old["costs"],
    }
