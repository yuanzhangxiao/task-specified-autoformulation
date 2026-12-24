"""Optional public memory proposals at the first graph search, before any fits."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts import orion_fitting, orion_signed
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, protected, release

from . import initial, propose, search, train, worker

PLAN = ids.PROJECT / "docs/PHASE_C_LATENT_CONSTRUCTION_CHECK.md"


def sources() -> dict:
    return {
        "plans": [ids.sha(PLAN), train.sources()],
        "initial": ids.sha(Path(initial.__file__)),
        "entry": ids.sha(Path(__file__)),
        "original": release.implementation(),
        "policy": protected.POLICY,
    }


def attach(
    root: Path, text: str, rows: list[dict], bank: dict, key: str | None
) -> dict:
    roster = initial.compile_roster(bank, key)

    def constructor(request, data, count):
        if (
            count != 2
            or content_hash(data) != content_hash(rows)
            or content_hash(request) != bank["request"]
        ):
            raise ValueError("A different construction request reached the fitter")
        return roster

    engine = release.route(text, rows)
    fit_public = {
        "protected": orion_fitting.fit_public,
        "signed": orion_signed.fit_public,
    }[engine]
    result = fit_public(
        root,
        text,
        rows,
        parents=2,
        calls=protected.POLICY["calls"],
        recovery=True,
        constructor=constructor,
        constructor_id=content_hash([bank["request"], roster]),
    )
    model = result["model"]
    audit = protected.review(model, rows) if model else None
    active = False
    if key and model and model["id"].startswith("p01"):
        offer = bank["candidates"][key]
        u, y, _ = offer["offer"]["link"]
        latent = offer["state"]
        new = model["fit"]["effective_sources"]
        active = u in new.get(latent, []) and latent in new.get(y, [])
    return {
        "receipt": result[ids.DIGEST],
        "engine": engine,
        "route": result["route"],
        "reason": result["reason"],
        "work": result["work"],
        "stage": result["stage"],
        "audit": audit,
        "selected": model["id"] if model else None,
        "active": active,
    }


def one(root: Path, name: str, public: str, links: dict, pin: str) -> dict:
    """Identical choices share a single immutable fit in all conditions."""
    path = root / name
    text, rows = release.packet(design.ROOT / "compiled" / name)
    if content_hash([text, rows]) != public:
        raise ValueError("Registration and training input differ")
    parent = content_hash([pin, public])
    with _lock(path):
        bank = locks.stage(path, "bank", parent, lambda: initial.build(text, rows))
        arms = {"algorithm": initial.select(bank, set())}
        arms.update({m: initial.select(bank, set(group)) for m, group in links.items()})
        receipts = {}
        for arm, policy in arms.items():
            choice = policy["key"]
            label = choice or "ordinary"
            if label in receipts:
                continue
            key = content_hash(
                [parent, label, bank["request"], content_hash(bank["batch"])]
            )
            print(name, arm, label, flush=True)
            report = locks.stage(
                path,
                label,
                key,
                lambda choice=choice, label=label: attach(
                    path / label, text, rows, bank, choice
                ),
            )
            ids.read(path / label / "choice.json", report["receipt"])
            receipts[label] = report
            print(
                name,
                arm,
                report["route"],
                report["selected"],
                report["active"],
                flush=True,
            )
        return {
            "public": public,
            "bank": sealed_read(path / "bank.json")[ids.DIGEST],
            "arms": arms,
            "data": receipts,
        }


def learn(root: Path, docs: list[Path], models: list[str], workers: int) -> dict:
    method = design.method()
    cohort = train.cohort(method, docs)
    ledgers = {
        k: propose.collect(root / "prompts" / k, propose.plans(docs, k)) for k in models
    }
    directory = root / "early"
    profile = "-".join(["algorithm", *models])
    with _lock(directory):
        proposal_hashes = {k: content_hash(v) for k, v in ledgers.items()}
        plan = {
            "method": method[ids.DIGEST],
            "cohort": list(cohort),
            "sources": sources(),
        }
        pin = ids.write(directory / "plan.json", plan)[ids.DIGEST]
        jobs = {}
        for name, task in cohort.items():
            bind = task["binding"]
            doc = task["document"]
            links = {
                owner: search.proposals(
                    [r for r in seq if r["document"] == doc], bind["names"], doc
                )
                for owner, seq in ledgers.items()
            }
            jobs[name] = (directory, name, bind["public"], links, pin)
        cases = execute(one, jobs, workers)
        if sources() != plan["sources"]:
            raise ValueError("Implementation changed while fitting")
        return ids.write(
            directory / (profile + ".json"),
            {"plan": pin, "profile": profile, "calls": proposal_hashes, "cases": cases},
        )


def read(root: Path, method: dict, commitment: str, models: list[str]) -> dict:
    profile = "-".join(["algorithm", *models])
    seal = ids.read(root / (profile + ".json"), commitment)
    plan = ids.read(root / "plan.json", seal["plan"])
    if (
        plan["sources"] != sources()
        or plan["method"] != method[ids.DIGEST]
        or plan["cohort"] != sorted(seal["cases"])
    ):
        raise ValueError("Different initial graph protocol")
    for name, case in seal["cases"].items():
        if case["public"] != method["tasks"][name]["binding"]["public"]:
            raise ValueError("Misassigned task")
        ids.read(root / name / "bank.json", case["bank"])
        for k, v in case["data"].items():
            ids.read(root / name / k / "choice.json", v["receipt"])
    return seal


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument(
        "--models", nargs="*", choices=list(worker.MODELS), default=list(worker.MODELS)
    )
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(learn(args.root, args.docs, args.models, args.workers)[ids.DIGEST])
