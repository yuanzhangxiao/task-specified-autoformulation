"""Run complete and screened searches independently. Audit afterwards."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.staged_topology import content_hash
from scripts.competing_hypotheses import grammar, numerics
from scripts.ordered_assessment.storage import array_digest

from . import protocol
from .queries import Queries, Search, search
from .shared import Job, Work, prepare

ORDERS = ("full", "random", "priority")
SEED = 864301


def attest(
    program: grammar.Program, f: numerics.Fold, work: Work, result: Search
) -> tuple[dict, int]:
    """Replay just the selected settings, outside the timed search."""
    index = {h.key: i for i, h in enumerate(program.bank)}
    chunked = {j.graph for j in work.jobs if j.index == -1}
    chosen = {}
    replayed = 0
    for a in result.answers.values():
        if a is None or a.tag in chosen:
            continue
        i = index[a.key]
        start = a.index if i in chunked else 0
        job = Job(i, -1 if i in chunked else a.index, 0.0)
        p = next(islice(work.predict(job), start, None))
        replayed += start + 1
        p.check(f)
        if p.fit_score(f) != a.error or p.warnings(f, f.fit) != a.warnings:
            raise ArithmeticError("Unstable winner")
        chosen[a.tag] = dict(
            asdict(a),
            rates=list(p.rates),
            coefficients=p.coefficients,
            rank=p.rank,
            predictions={k: array_digest(x) for k, x in p.values.items()},
        )
    labels = {n: a.tag if a else None for n, a in result.answers.items()}
    return {"choices": labels, "fits": chosen}, replayed


def audit(reference: Search, work: Work, other: Search) -> dict:
    """Every requested structural setting has to be visited or justified."""
    losses = {(i, j): (s, w) for i, j, s, w in reference.visits}
    if len(losses) != len(reference.visits) or other.answers != reference.answers:
        raise AssertionError("Duplicate reference setting or divergent decisions")
    visits = {}
    for i, j, s, w in other.visits:
        if (i, j) in visits or losses[i, j] != (s, w):
            raise AssertionError("Operator mismatch")
        visits[i, j] = s
    skipped = set(other.skipped)
    by_graph = {}
    for i, j in losses:
        by_graph.setdefault(i, []).append(j)
    accounted = set()
    gaps = []
    for job in work.jobs:
        for j in by_graph[job.graph] if job.index == -1 else [job.index]:
            key = (job.graph, j)
            if key in accounted or (job in skipped) == (key in visits):
                raise AssertionError("Incorrect accounting")
            accounted.add(key)
            gaps.append(losses[key][0] - job.floor)
    if accounted != losses.keys() or min(gaps) < 0:
        raise ArithmeticError("Missing setting or unsound bound")
    return {
        "max_excess": max(0.0, -min(gaps)),
        "minimum_slack": min(gaps),
        "audited": len(gaps),
    }


def evaluate(task, rows, i: int, j: int, timing: Path) -> dict:
    t = protocol.clock()
    program = grammar.compile_program(task)
    q = Queries.compile(program)
    times = {"compile": protocol.elapsed(t)}
    runs = {}
    costs = {}
    signatures = {}
    turn = (2 * i + j) % len(ORDERS)
    for order in (*ORDERS[turn:], *ORDERS[:turn]):
        t = protocol.clock()
        f = numerics.split(task, rows, j)
        work = prepare(program, f, screen=order != "full")
        preparation = protocol.elapsed(t)
        r = search(q, program, f, work, order, (SEED, i, j))
        total = protocol.elapsed(t)
        verify = protocol.clock()
        sig, extra = attest(program, f, work, r)
        times[order] = {
            "preparation": preparation,
            "total": total,
            "verification": protocol.elapsed(verify),
        }
        signatures[order] = sig
        runs[order] = (work, r)
        costs[order] = {
            "jobs": len(work.jobs),
            "positive": r.positive,
            "graph_visits": len({k for k, _, _, _ in r.visits}),
            "settings": len(r.visits),
            "skipped_jobs": len(r.skipped),
            "shared_solves": work.shared_solves,
            "blocks": work.blocks,
            "upstream": work.upstream,
            "fallbacks": work.fallbacks,
            "verification_replays": extra,
            "finalist_ranks": sorted(r.ranked),
            "visited_sha256": content_hash(r.visits),
            "jobs_sha256": content_hash(
                [(z.graph, z.index, z.floor) for z in work.jobs]
            ),
        }
    oracle = runs["full"][1]
    for name, (work, r) in runs.items():
        costs[name]["audit"] = audit(oracle, work, r)
        if signatures[name] != signatures["full"]:
            raise AssertionError("Selected forecast or fit changed")
    if runs["priority"][0].jobs != runs["random"][0].jobs:
        raise AssertionError("The two arms must receive identical bounds")
    if len(runs["priority"][1].visits) > len(runs["random"][1].visits):
        raise AssertionError(
            "An avoidable visit occurred in increasing lower bound order"
        )
    rules = Counter(m.kind for m in task.mechanisms)
    record = {
        "index": [i, j],
        "requirements": len(program.requirements),
        "kinds": dict(rules),
        "graphs": len(program.bank),
        "comparisons": len(q.labels),
        "unique_queries": len(q.groups),
        "arms": costs,
        "finalists": signatures["full"],
    }
    atomic_json(timing, {"result_sha256": content_hash(record), "timing": times})
    return record


def run(**kwargs) -> dict:
    return protocol.public_study(
        **kwargs,
        config={"name": "screen_fit_1", "seed": SEED, "orders": ORDERS},
        code=protocol.identity(("fit_study", "queries", "shared", "envelope")),
        evaluate=evaluate,
    )


if __name__ == "__main__":
    print(json.dumps(run(**protocol.cli(__doc__))))
