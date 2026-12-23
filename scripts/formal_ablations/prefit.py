"""Move necessary graph and mean-loss tests across a fixed numerical fit.

Recreate all unedited rosters, including members that lost the race for
one of two expensive full fits. This is a computation experiment. Its
bounded numerical winners cannot replace the registered forecasts.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic, process_time

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fit
from autoformalism.research import joint_construction, structural_error
from autoformalism.research.staged_fit_search import weights
from autoformalism.staged_topology import content_hash
from scripts import orion_signed_engine as signed
from scripts.graph_family.train import execute
from scripts.graph_release import locks, pool, release
from scripts.graph_release.topology import Fact, Graph

from . import design

LIMIT = 36
ORDERS = ("early", "late")


def forward(g: Graph, needed: frozenset[Fact]) -> frozenset[Fact]:
    """Independent positive-length reachability, including delayed and initial paths."""
    adjacent = defaultdict(set)
    for u, v in g.edges:
        adjacent[u].add(v)
    reach = {}
    for start in g.states.union(f.source for f in needed):
        visited = set()
        stack = list(adjacent[start])
        while stack:
            node = stack.pop()
            if node not in visited:
                visited.add(node)
                stack.extend(adjacent[node])
        reach[start] = visited

    def allows(u: str, y: str, kind: str) -> bool:
        if kind == "path":
            return y in reach[u]
        through = {x for x in g.states if x == y or y in reach[x]}
        if kind == "initial":
            return any((u, x) in g.initial for x in through)
        if kind == "delayed_path":
            through -= {u, y}
        elif kind != "memory":
            raise ValueError("Unrecognized transmission type")
        return bool(through & reach[u])

    return frozenset(t for t in needed if allows(*t))


def inspect(g: Graph, rules: pool.Constraints, *, independent: bool) -> dict:
    """Check all original clauses, including ones subsumed in the search."""
    public = rules.panel["public"]
    witnesses = rules.panel["witnesses"]
    observations = [w["any_of"] for w in witnesses]
    wanted = rules.forbidden.union(*public, *observations)
    support = (
        forward(g, wanted)
        if independent
        else g.support(frozenset(f.target for f in wanted))
    )
    evidence = {
        "forbidden": bool(rules.forbidden & support),
        "public_missing": [
            i for i, c in enumerate(public) if not support.intersection(c)
        ],
        "training_missing": [
            i for i, c in enumerate(observations) if not support.intersection(c)
        ],
    }
    if (not any(evidence.values())) != rules.admissible(g):
        raise ValueError("Independent or unreduced clauses disagree")
    return evidence


def menu(root: Path, name: str, tag: str) -> dict:
    """Repeat the registered nomination up to the first graph screen."""
    text, rows = release.packet(root / "compiled" / name)
    if content_hash([text, rows]) != tag:
        raise ValueError("Changed training rows")
    stored = (
        root
        / "run/construction/cohort/fits"
        / tag
        / "panel/base/study/basis/public/fit/base/first"
    )
    branch = sealed_read(stored / "export.json")
    if branch["public"] != tag:
        raise ValueError("Unmatched construction path")
    mode = branch["engine"]
    if mode not in {"protected", "signed"}:
        return {"reason": "different_representation", "engine": mode}
    source = stored / mode / "fit"
    if mode == "protected":
        source /= "joint"
    if not (source / "roster.json").is_file():
        # A different mathematical route can stop before graph enumeration.
        return {"reason": "no_graph_roster", "engine": mode}
    doc = sealed_read(source / "intake.json")
    if doc["plan"] != sealed_read(source / "plan.json")["artifact_sha256"]:
        raise ValueError("Intake and graph pool differ")
    c, screen = doc["contract"], doc["screen"]
    request = joint_construction.requests(c, rows, screen)
    old = sealed_read(source / "roster.json")
    reproduced = pool.generate(request, rows, pool.POLICY["seed_width"])
    if locks.plain(reproduced) != old["result"]:
        raise ValueError("Reconstructed shortlist differs from registered construction")
    seen = {}
    for n in (pool.POLICY["seed_width"], pool.POLICY["width"]):
        pending = joint_construction.generate(request, rows, n)
        for item in pending["candidates"]:
            seen.setdefault(content_hash(item), item)
    checks = reproduced["graph_screen"]["pool"]
    if list(seen) != [q["key"] for q in checks]:
        raise ValueError("Candidate set or order differs from frozen roster")
    return {
        "engine": mode,
        "contract": c,
        "roster": old["artifact_sha256"],
        "checks": checks,
        "shortlist": reproduced["provenance"],
        "specs": seen,
    }


def _start(c: dict, spec: dict, rows: list) -> tuple[object, dict]:
    support = fit.analyze_support(c, spec, rows)
    cls = signed.Engine if signed.FREE in c["target_domains"].values() else fit._Engine
    evaluator = cls(c, spec, rows, support, 100)
    weights_by_sample = weights(evaluator.rows, evaluator.names, [], [])
    saved = evaluator.search(evaluator.start, weights_by_sample, LIMIT)
    return evaluator, saved


def _certify(
    c: dict, spec: dict, rows: list, graph: Graph, rules: pool.Constraints, early: bool
) -> dict:
    audit = inspect(graph, rules, independent=not early)
    if any(audit.values()):
        return {"excluded": "graph", "graph": audit}
    report = structural_error.assess(c, spec, rows)
    return {
        "excluded": "mean" if report["mean_excluded"] else None,
        "graph": audit,
        "floor": report["training_nmse_lower_bound"],
        "mean_limit": report["mean_limit"],
        "bound_status": report["status"],
    }


def _finish(evaluator, point, graph: Graph, rules: pool.Constraints):
    verified = evaluator.replay(point)
    if verified is None:
        return {
            "accepted": False,
            "reason": point.get("replay_reasons") or ["no_feasible_point"],
        }
    fit_record, replay = verified
    effective = frozenset(
        (u, v)
        for v, sources in fit_record["effective_sources"].items()
        for u in sources
    )
    if not effective <= graph.edges:
        raise ValueError("Fit introduced new edges")
    post = Graph(graph.states, effective, graph.initial)
    eligible = not any(inspect(post, rules, independent=True).values())
    return {
        "accepted": eligible,
        "reason": [] if eligible else ["inactive_route"],
        "loss": replay["nmse"],
        "gap": replay["features"]["grid_gap"],
        "point": content_hash(point["parameters"]),
        "effective": sorted(effective),
    }


def compare_one(
    c: dict, spec: dict, rows: list, rules: pool.Constraints, early: bool
) -> dict:
    """One bounded start. Neither direction sees the other's audit or fitted point."""
    timing = {}

    def measure(label, func, *args):
        t0, cpu = monotonic(), process_time()
        answer = func(*args)
        timing[label] = {"wall": monotonic() - t0, "cpu": process_time() - cpu}
        return answer

    graph = measure("validate", Graph.from_spec, spec)
    proof = None
    if early:
        proof = measure("certificate", _certify, c, spec, rows, graph, rules, True)
        if proof["excluded"]:
            return {"proof": proof, "fit": None, "timing": timing, "accepted": False}
    evaluator, point = measure("fit", _start, c, spec, rows)
    if not 0 < point["calls"] <= LIMIT:
        raise ValueError("Invalid numerical budget")
    if proof is None:
        proof = measure("certificate", _certify, c, spec, rows, graph, rules, False)
    final = (
        {"accepted": False}
        if proof["excluded"]
        else measure("verify", _finish, evaluator, point, graph, rules)
    )
    return {
        "proof": proof,
        "fit": {k: point[k] for k in ("calls", "failures", "stop")},
        "timing": timing,
        **final,
    }


def _answer(results: dict) -> dict:
    accepted = {k: v["loss"] for k, v in results.items() if v["accepted"]}
    best = min(accepted.values(), default=None)
    work = Counter()
    for item in results.values():
        for key, times in item["timing"].items():
            for metric, value in times.items():
                work[metric] += value
                work[key + "_" + metric] += value
    return {
        "accepted": accepted,
        "best": best,
        "tied": sorted(k for k, v in accepted.items() if v == best),
        "fits": sum(r["fit"] is not None for r in results.values()),
        "calls": sum((r["fit"] or {}).get("calls", 0) for r in results.values()),
        "timing": dict(work),
    }


def agree(early: dict, late: dict) -> None:
    """Demand identical proof, effective graph, parameters and replay losses."""
    if early.keys() != late.keys():
        raise ValueError("Incomplete comparison")
    for key, a in early.items():
        b = late[key]
        if b["fit"] is None or (a["fit"] is None) != bool(a["proof"]["excluded"]):
            raise ValueError("Invalid skip")
        if a["proof"] != b["proof"] or a["accepted"] != b["accepted"]:
            raise ValueError("Independent decision differs")
        if a["fit"]:
            for k in a.keys() | b.keys():
                if k != "timing" and a[k] != b[k]:
                    raise ValueError("Common solve differs")


def _panel(root: Path, dest: Path, name: str, tag: str, index: int, plan: str) -> dict:
    folder = dest / tag
    with _lock(folder):
        inputs = locks.stage(
            folder, "menu", content_hash([plan, tag]), lambda: menu(root, name, tag)
        )
        if "reason" in inputs:
            return inputs
        _, rows = release.packet(root / "compiled" / name)
        contract = inputs["contract"]
        start, cpu = monotonic(), process_time()
        rules = pool.compile_cuts(contract, rows)
        compiled = {"wall": monotonic() - start, "cpu": process_time() - cpu}
        # Count common clause compilation once per policy, even on resume.
        compiled = locks.stage(
            folder, "cuts", plan, lambda: {"time": compiled, "rules": rules.panel}
        )
        if locks.plain(rules.panel) != compiled["rules"]:
            raise ValueError("Changed graph restrictions")
        trials = {order: {} for order in ORDERS}
        for i, (spec_id, item) in enumerate(inputs["specs"].items()):
            if content_hash(item) != spec_id:
                raise ValueError("Changed formula")
            for order in ORDERS if (i + index) % 2 == 0 else ORDERS[::-1]:
                key = content_hash([plan, tag, spec_id, order])
                result = locks.stage(
                    folder,
                    order + "-" + spec_id,
                    key,
                    lambda trial=order, spec=item: compare_one(
                        contract, spec, rows, rules, trial == "early"
                    ),
                )
                trials[order][spec_id] = result
        agree(trials["early"], trials["late"])
        graph = {}
        for check in inputs["checks"]:
            row = trials["early"][check["key"]]["proof"]
            if (row["excluded"] != "graph") != check["structurally_eligible"]:
                raise ValueError(
                    "Registered and reconstructed graph decisions disagree"
                )
            graph[check["key"]] = row
        result = {
            "roster": inputs["roster"],
            "engine": inputs["engine"],
            "edit_attempts": sum("completion" in r for r in inputs["checks"]),
            "repaired": sum(
                r["origin"] == "graph_completion" for r in inputs["shortlist"]
            ),
            "shortlist": [row["spec_sha256"] for row in inputs["shortlist"]],
            "proofs": graph,
            "compilation": compiled["time"],
            "evidence": content_hash(trials),
            **{k: _answer(v) for k, v in trials.items()},
        }
        print(
            tag[:8],
            result["early"]["fits"],
            result["late"]["fits"],
            len(result["early"]["accepted"]),
            flush=True,
        )
        return locks.plain(result)


def compare(root: Path, dest: Path, workers: int) -> dict:
    primary = design.method()
    cfg = design.experiment(primary, "exhaust-initial-menu") | {
        "calls": LIMIT,
        "orders": ORDERS,
        "policy": pool.POLICY,
    }
    with _lock(dest):
        pin = locks.pin(dest, cfg, design.sources("prefit"))
        jobs = {
            name: (root, dest, name, s["public"], j, pin)
            for j, (name, s) in enumerate(sorted(primary["manifest"]["tasks"].items()))
        }
        result = execute(_panel, jobs, workers)
        return sealed_write(dest / "verified.json", {"plan": pin, "tasks": result})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=design.ROOT)
    cli.add_argument("--dest", type=Path, default=design.OUTPUT / "prefit")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(compare(args.root, args.dest, args.workers)["artifact_sha256"])
