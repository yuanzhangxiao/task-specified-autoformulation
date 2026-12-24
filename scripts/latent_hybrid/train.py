"""Replay an immutable trained prefix, screen, fit and seal each graph shortlist."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks import forecast
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import predict, run, shapes

from . import fit, graph, propose, screen, search, worker

PLAN = ids.PROJECT / "docs/PHASE_C_LATENT_HYBRID_PLAN.md"


def sources() -> dict:
    """Pin the extension independently of the original frozen source receipt."""
    return {
        "plan": ids.sha(PLAN),
        "modules": {
            k: ids.sha(Path(__file__).with_name(k + ".py"))
            for k in (
                "__init__",
                "worker",
                "propose",
                "graph",
                "screen",
                "fit",
                "search",
                "train",
            )
        },
        "runtime": _runtime(),
    }


def base(name: str, info: dict, task: dict) -> tuple:
    """Reconstruct and verify exactly the graph and numerical rule being extended."""
    root = design.ROOT
    binding = task["binding"]
    forecast.validate(binding, binding[ids.DIGEST])
    _, decision, saved = design.case(root, name, info)
    record, rows, proof, study = run.case(
        root / "run", root / "compiled", name, info["ref"]
    )
    rule = saved["primary"]
    if (
        not rule
        or study is None
        or rule["route"] is not None
        or rule["parts"] < 4
        or info["spec"]["selection"] != binding["selection"]
        or info["spec"]["public"] != binding["public"]
        or {binding["names"][k]: v for k, v in study.scales.items()} != task["scales"]
    ):
        raise ValueError("No matching directly extensible frozen graph")
    team, audit = predict.bind(record, rule, proof, [inputs(r) for r in rows])
    if audit != saved["graph"] or team.law.targets != study.team.law.targets:
        raise ValueError("Different parent or coordinate order")
    study = replace(study, team=team)
    n = rule["parts"]
    grid = {"fit": n // 4, "check": n // 2, "fine": n}
    original = study.review(rule["model"], grid)
    if original["problems"] or not np.isclose(
        original["report"]["nmse"],
        decision["result"]["report"]["nmse"],
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ArithmeticError("Unconfirmed frozen forecast")
    return study, proof, rule["model"], grid, original, audit


def case(root: Path, name: str, info: dict, task: dict, ledger: dict, pin: str) -> str:
    """Reuse a common fit once, recording its cost independently for each arm."""
    key = content_hash([pin, name, task["binding"][ids.DIGEST]])
    path = root / name
    with _lock(path):
        if (path / "choice.json").exists():
            return read_case(root, name, key)[ids.DIGEST]
        study, proof, model, grid, before, audit = base(name, info, task)
        panel = locks.stage(
            path, "panel", key, lambda: screen.screen(study, proof, model, grid["fit"])
        )
        proposed = {
            owner: search.proposals(replies, task["binding"]["names"], task["document"])
            for owner, replies in ledger.items()
        }
        chosen = search.shortlist(panel, proposed)
        needed = {k for u in chosen.values() for k in u}
        results = {}
        for offer in panel["offers"]:
            k = search.label(graph.Link(*offer["link"]))
            if k in needed:
                results[k] = locks.stage(
                    path,
                    "fit-" + k,
                    key,
                    lambda offer=offer: fit.evaluate(
                        study, proof, model, grid, before, offer, panel["times"]
                    ),
                )
                print(name, k, results[k]["optimum"]["calls"], flush=True)
        decision = search.selection(panel, proposed, results)
        report = before["report"]
        decision.update(
            {
                "plan": key,
                "document": task["document"],
                "selection": task["binding"]["selection"],
                "grid": grid,
                "inherited_obstructions": audit["obstructions"],
                "original": {k: report[k] for k in ("nmse", "per_target", "minimum")}
                | {"features": shapes.counts(report)},
                "events": len(study.rows),
                "panel": panel,
                "fits": results,
            }
        )
        saved = ids.write(path / "choice.json", locks.plain(decision))
        print(
            "sealed",
            name,
            {k: d["id"] for k, d in decision["decisions"].items()},
            flush=True,
        )
        return saved[ids.DIGEST]


def read_case(root: Path, name: str, key: str) -> dict:
    data = sealed_read(root / name / "choice.json")
    if data["plan"] != key:
        raise ValueError("Changed training inputs")
    for branch, receipt in [
        ("panel", data["panel"]),
        *[(f"fit-{k}", v) for k, v in data["fits"].items()],
    ]:
        ids.read(
            root / name / (branch + ".json"),
            content_hash({"plan": key, "value": receipt}),
        )
    return data


def cohort(method: dict, docs: list[Path]) -> dict[str, dict]:
    """Condition on explicit public documents. Never branch on benchmark names."""
    tasks = {}
    for p in docs:
        name = p.parent.name
        if name in tasks or "/" in name or name in ("", ".", ".."):
            raise ValueError("Invalid case list")
        task = method["tasks"][name]
        if ids.sha(p) != task["document"]:
            raise ValueError("Wrong public task")
        search.roles(task["binding"]["formal"])
        tasks[name] = task
    if not tasks:
        raise ValueError("No public documents")
    return dict(sorted(tasks.items()))


def learn(
    root: Path, docs: list[Path], trained: Path, models: list[str], workers: int
) -> dict:
    method = design.method()
    tasks = cohort(method, docs)
    roster = design.roster(design.ROOT, method)
    if set(models) - worker.MODELS.keys() or len(set(models)) != len(models):
        raise ValueError("Unknown or repeated proposer")
    ledgers = {k: propose.collect(root / k, propose.plans(docs, k)) for k in models}
    with _lock(trained):
        cfg = {
            "method": method[ids.DIGEST],
            "sources": sources(),
            "tasks": list(tasks),
            "calls": {k: content_hash(v) for k, v in ledgers.items()},
        }
        pin = ids.write(trained / "plan.json", cfg)[ids.DIGEST]
        jobs = {}
        for name, task in tasks.items():
            answers = {
                k: [r for r in seq if r["document"] == task["document"]]
                for k, seq in ledgers.items()
            }
            jobs[name] = (trained, name, roster[name], task, answers, pin)
        seals = execute(case, jobs, workers)
        if sources() != cfg["sources"]:
            raise ValueError("Training code changed during fit")
        return ids.write(trained / "sealed.json", {"plan": pin, "cases": seals})


def read(root: Path, method: dict, commitment: str) -> tuple[dict, dict]:
    """Authenticate all policies before seeing even the evaluation schedules."""
    seal = ids.read(root / "sealed.json", commitment)
    plan = ids.read(root / "plan.json", seal["plan"])
    if (
        plan["sources"] != sources()
        or plan["method"] != method[ids.DIGEST]
        or plan["tasks"] != sorted(seal["cases"])
    ):
        raise ValueError("Unexpected forecast cohort")
    policies = {}
    for name, k in seal["cases"].items():
        task = method["tasks"][name]
        key = content_hash([seal["plan"], name, task["binding"][ids.DIGEST]])
        choice = ids.check(read_case(root, name, key), k)
        if choice["selection"] != task["binding"]["selection"]:
            raise ValueError("Swapped frozen prefix")
        policies[name] = choice
    return plan, policies


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument(
        "--models", nargs="*", choices=list(worker.MODELS), default=list(worker.MODELS)
    )
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = learn(
        args.root / "prompts", args.docs, args.root / "train", args.models, args.workers
    )
    print(result[ids.DIGEST])
