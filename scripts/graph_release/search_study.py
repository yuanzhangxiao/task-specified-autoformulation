"""Independent bounded-search comparison. Enumeration, costs and gaps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write

from . import locks
from .evidence import Screen
from .search import Edit, Problem, Solution, search
from .topology import Fact, Graph

PROTOCOL = {
    "seed": 88973,
    "small": 72,
    "widths": [9, 11, 13],
    "keep": 3,
    "budget": 13,
    "large": [4, 8, 12, 16, 20],
    "limit": 4096,
    "cutoffs": [2, 8, 32, 128],
}


def _facts(g: Graph, targets: set[str]) -> set[Fact]:
    """Reference implementation via transitive closure in forward direction."""
    symbols = sorted(
        set().union(g.states, targets, *(set(e) for e in g.edges | g.initial))
    )
    path = {s: set() for s in symbols}
    for u, v in g.edges:
        path[u].add(v)
    for k in symbols:
        for s in symbols:
            if k in path[s]:
                path[s].update(path[k])
    facts = set()
    for y in targets:
        for u in symbols:
            if y in path[u]:
                facts.add(Fact(u, y))
            for s in g.states:
                if s != y and y not in path[s]:
                    continue
                if (u, s) in g.initial:
                    facts.add(Fact(u, y, "initial"))
                if s in path[u]:
                    facts.add(Fact(u, y, "memory"))
                    if s != u and s != y:
                        facts.add(Fact(u, y, "delayed_path"))
    return facts


def _accept(chosen: tuple[int, ...]) -> bool:
    """Simulate an extra fit gate that can reject a minimal structural graph."""
    return sum((j + 2) * (j + 1) for j in chosen) % 5 != 0


def _brute(p: Problem, budget: int) -> dict:
    """Check all subsets independently, including ties and shared charges."""
    targets = {f.target for f in p.requests}
    explored = tests = passed = 0
    all_good = []
    for k in range(len(p.edits) + 1):
        for chosen in combinations(range(len(p.edits)), k):
            explored += 1
            edits = [p.edits[i] for i in chosen]
            cost = sum(e.cost for e in edits) + len(
                set().union(*(e.resources for e in edits))
            )
            if cost > budget:
                continue
            passed += 1
            g = p.base
            for e in edits:
                g = g | e.graph
            facts = _facts(g, targets)
            if facts & p.forbidden or any(not c & facts for c in p.required):
                continue
            e = p.evidence
            if e is not None:
                missed = [i for i, c in enumerate(e.clauses) if not c & facts]
                if np.any(e.charge[missed].sum(axis=0) >= 1.0):
                    continue
            tests += 1
            if _accept(chosen):
                all_good.append(Solution(cost, chosen))
    return {
        "subsets": explored,
        "in_budget": passed,
        "tested": tests,
        "feasible": len(all_good),
        "best": sorted(all_good)[: PROTOCOL["keep"]],
    }


def random_problem(i: int) -> Problem:
    """No physical meaning. Include cycles, shared state costs and overlapping cuts."""
    rng = Random(PROTOCOL["seed"] + i)
    roles = "abcxyz"

    def edge(j: int) -> Edit:
        graph = Graph(
            frozenset(rng.sample(list("xyz"), rng.randrange(1, 3))),
            frozenset(
                (rng.choice(roles), rng.choice("xyz"))
                for _ in range(rng.randrange(1, 4))
            ),
            frozenset({(rng.choice("op"), rng.choice("xyz"))})
            if rng.random() < 0.35
            else frozenset(),
        )
        return Edit(
            str(j),
            graph,
            rng.choice((1, 1, 2, 3)),
            frozenset(rng.sample(list("jkl"), rng.randrange(2))),
        )

    n = PROTOCOL["widths"][i % len(PROTOCOL["widths"])]
    edits = tuple(edge(j) for j in range(n))
    base = Graph(frozenset({"y"}), frozenset({("z", "y")}))
    union = base
    for e in edits:
        union |= e.graph
    can = sorted(_facts(union, {"x", "y"}))

    def clause():
        return frozenset(rng.sample(can, min(len(can), rng.randrange(1, 4))))

    required = [clause() for _ in range(3)]
    if i % 9 == 0:
        required.append(frozenset({Fact("never", "y")}))
    test = Screen(
        (clause(), clause(), clause()),
        np.array([[0.25, 0.5], [0.5, 0.5], [0.5, 0.125]]),
        3,
        0.05,
    )
    bans = frozenset(rng.sample(can, i % 3))
    return Problem(base, edits, tuple(required), bans, test)


def small(i: int) -> dict:
    p = random_problem(i)
    goal = PROTOCOL["keep"]
    budget = PROTOCOL["budget"]
    reference = _brute(p, budget)
    expected = reference.pop("best")
    options = {"keep": goal, "budget": budget, "accept": _accept}
    methods = {}
    for mode in ("unpacked", "packed"):
        run = search(
            p, **options, packing=mode == "packed", nodes=2 ** len(p.edits) + 1
        )
        if not run.exact or list(run.solutions) != expected:
            raise ArithmeticError(f"Reference disagrees at {i} and {mode}")
        methods[mode] = run.work
    out = []
    for cutoff in PROTOCOL["cutoffs"]:
        trial = search(p, keep=1, budget=budget, accept=_accept, nodes=cutoff)
        found = trial.solutions[0].cost if trial.solutions else None
        lower = min([v for v in (found, trial.frontier) if v is not None], default=None)
        if expected and (
            lower is None
            or lower > expected[0].cost
            or (found is not None and found < expected[0].cost)
        ):
            raise ArithmeticError("Optimum outside bracket")
        if trial.exact and list(trial.solutions) != expected[:1]:
            raise ArithmeticError("Premature stop")
        out.append(
            {"budget": cutoff, "lower": lower, "upper": found, "exact": trial.exact}
        )
    return {
        "index": i,
        "edits": len(p.edits),
        "brute": reference,
        "best": [asdict(s) for s in expected],
        "methods": methods,
        "stops": out,
    }


def structured(size: int, *, ties: bool = False) -> Problem:
    """Three competing routes per intervention plus irrelevant actions.

    A shared state feeds all readouts. Each channel must feed it, or take a
    mediated/expensive path. Optional decoys double the naive expansion.
    """
    base = Graph(frozenset({"common"}), frozenset({("common", "response")}))
    edits = []
    required = []
    for j in range(size):
        u = f"x{j}"
        required.append(frozenset({Fact(u, "response", "delayed_path")}))
        for k in range(3):
            m = f"mode_{j}_{k}"
            g = (
                Graph(frozenset({m}), frozenset({(u, m), (m, "response")}))
                if k
                else (Graph(edges=frozenset({(u, "common")})))
            )
            edits.append(Edit(f"{u}-{k}", g, 1 if ties else 1 + k))
        edits.append(Edit("extra" + u, Graph(edges=frozenset({(u, "spare")}))))
    return Problem(base, tuple(edits), tuple(required))


def wide(n: int, ties: bool = False) -> dict:
    p = structured(n, ties=ties)
    paths = {}
    for mode in ("packed", "unpacked"):
        run = search(p, nodes=PROTOCOL["limit"], packing=mode == "packed")
        cost = run.solutions[0].cost if run.solutions else None
        lower = min([v for v in [run.frontier, cost] if v is not None], default=None)
        if (
            lower is None
            or lower > n
            or (run.exact and cost != n)
            or (cost is not None and cost < n)
        ):
            raise ArithmeticError("Structured optimum outside bounds")
        paths[mode] = run.work | {"status": run.status, "upper": cost, "lower": lower}
    return {
        "requirements": n,
        "subsets": str(2 ** len(p.edits)),
        "analytic_optimum": n,
        "ties": ties,
        "methods": paths,
    }


def summarize(items: list, large: list) -> dict:
    result = {
        "problems": len(items),
        "infeasible": sum(not x["best"] for x in items),
        "wide": large,
    }
    result["brute"] = {
        k: sum(x["brute"][k] for x in items)
        for k in ("subsets", "in_budget", "tested", "feasible")
    }
    for mode in ("packed", "unpacked"):
        result[mode] = {
            k: sum(x["methods"][mode][k] for x in items)
            for k in ("expanded", "tested", "unreachable", "cost", "forbidden")
        }
    for i, limit in enumerate(PROTOCOL["cutoffs"]):
        s = [x["stops"][i] for x in items]
        result[str(limit)] = {
            "exact": sum(x["exact"] for x in s),
            "cost_closed": sum(
                x["upper"] is not None and x["lower"] == x["upper"] for x in s
            ),
            "feasible_found": sum(x["upper"] is not None for x in s),
        }
    return result


def run(root: Path) -> dict:
    with _lock(root):
        version = locks.revision(
            "search_study", "topology", "search", "evidence", "contrasts"
        )
        pin = locks.pin(root, PROTOCOL, version)
        items = [
            locks.stage(root, f"small-{i:03}", pin, lambda i=i: small(i))
            for i in range(PROTOCOL["small"])
        ]
        large = [
            locks.stage(root, f"wide-{n:02}-{int(t)}", pin, lambda n=n, t=t: wide(n, t))
            for t in (False, True)
            for n in PROTOCOL["large"]
        ]
        return sealed_write(
            root / "summary.json", {"plan": pin, **summarize(items, large)}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(run(parser.parse_args().root)["artifact_sha256"])
