"""Lock training decisions for all branches, without loading forecast schedules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import runner
from scripts.model_discovery import inputs
from scripts.protected_functions import enrollment
from scripts.protected_functions import issue as previous
from scripts.scratch_transfer import paired, registry, study, training

from . import backup, menu, solver

PLAN = ids.PROJECT / "docs/PHASE_C_ROBUST_TRANSFER_PLAN.md"
PIN = "cf663d1fb912be9897d22640380f2383f0a86337891ddd5910280b9feac51f68"
MODULES = (
    "__init__",
    "models",
    "invariant",
    "solver",
    "surgery",
    "menu",
    "backup",
    "deploy",
    "study",
    "issue",
)


def version() -> dict:
    """Pin the executable method, while allowing separate post-lock analyses."""
    if ids.sha(PLAN) != PIN:
        raise ValueError("Registration changed")
    return {
        "plan": PIN,
        "previous": enrollment.version(),
        "base": p.digest(runner.sources()),
        "modules": {k: ids.sha(Path(__file__).with_name(k + ".py")) for k in MODULES},
    }


def registered() -> list[str]:
    return [
        *enrollment.registered(),
        *(f"{arm}.s{rep}" for arm in backup.ARMS for rep in registry.REPS),
    ]


def history(j: paired.Job, protected: Path, original: dict, prior: dict):
    """Bind the routed model to the exact incumbent, construction pool and inputs."""
    base, lib, _ = enrollment.original(j, original)
    problem = inputs.load(j.packet, j.request)
    pool = ids.read(j.home / "frozen/initial/pool.json", base["pool"])
    directory = protected / "fits" / j.name
    receipt = prior["extension"]["result"]
    item = p.load(directory / "result.json", receipt)
    arm = f"routed.s{j.rep}"
    parent = p.load(directory / "models/routed.json", prior["models"][arm])
    point = parent["selected"]
    if (
        parent["arm"] != arm
        or parent["result"] != receipt
        or parent["inputs"] != problem.identity
        or parent["packet"] != j.packet.name
        or item["library"] != lib[ids.DIGEST]
        or parent["supported"] != menu.supported(problem, point)
        or any(
            parent[k] != item["decisions"]["routed"][k]
            for k in ("selected", "supported")
        )
    ):
        raise ValueError("Changed predecessor")
    keep = menu.commitments(training.screen_at(j.home / "library", lib), lib)
    return problem, pool, point, keep


def compare(
    search: solver.Search,
    pool: dict,
    parent: dict | None,
    keep: list[dict],
    *,
    single=False,
):
    """No information from an unrelated arm is passed into the numerical search."""
    problem = search.problem
    panel = menu.calculate(search, parent, keep, compact_only=single)
    bank, num = backup.train_backups(problem, pool, [*keep, parent])
    choices = {
        arm: backup.package(problem, parent, panel, arm, bank, num)
        for arm in (("combined",) if single else backup.ARMS)
    }
    summary = {
        "assignment": search.pin,
        "parent": backup.name(parent),
        "panel": panel,
        "archive": [
            {
                "key": backup.name(v),
                "loss": v["result"]["loss"],
                "size": list(solver.size(v)),
            }
            for v in bank
        ],
        "numeric": num,
        "decisions": {
            k: {
                "primary": v["primary"],
                "supported": v["supported"],
                "replacements": backup.verify(v),
            }
            for k, v in choices.items()
        },
    }
    return summary, choices


def _one(j, protected, root, original, prior, origin, verify):
    dest = root / "fits" / j.name
    source = prior["models"][f"routed.s{j.rep}"]
    setup = {"origin": origin, "routed": source, "job": j.bind()}

    def fit(cached):
        assignment = p.save(dest / "assignment.json", setup, verify=cached)
        problem, pool, point, keep = history(j, protected, original, prior)
        search = solver.Search(problem, dest, assignment, cached)
        summary, choices = compare(search, pool, point, keep)
        tag = p.save(dest / "result.json", summary, verify=cached)
        primary = {}
        replacements = {}
        models = {}
        for k, v in choices.items():
            label = f"{k}.s{j.rep}"
            primary[label] = v["primary"]
            replacements[label] = backup.verify(v)
            body = {
                "arm": label,
                "packet": j.packet.name,
                "inputs": j.commitment,
                "result": tag,
                **v,
            }
            models[label] = p.save(dest / "models" / (k + ".json"), body, verify=cached)
        return {
            "primary": primary,
            "replacements": replacements,
            "models": models,
            "assignment": assignment,
            "result": tag,
        }

    timed = training.timed(dest, "continuation", setup, fit, verify)
    return {**timed["result"], "work": timed["receipt"]}


def joined(items, prior, jobs):
    """Match every policy, no implicit fallback or cross-repetition substitution."""
    if set(items) != {j.name for j in jobs if j.rep is not None}:
        raise ValueError("Different matched jobs")
    result = {}
    for j in jobs:
        old = prior["jobs"][j.name]
        item = items.get(j.name, {})
        ext = item.get("models", {})
        names = {f"{k}.s{j.rep}" for k in backup.ARMS} if j.rep is not None else set()
        if (
            any(
                set(item.get(k, {})) != names
                for k in ("models", "primary", "replacements")
            )
            or set(old["models"]) & names
        ):
            raise ValueError("Lost or repeated treatment")
        result[j.name] = {
            **item,
            "models": old["models"] | ext,
            "primary": item.get("primary", {}),
            "replacements": item.get("replacements", {}),
        }
    return result


def bind(prior, pin):
    return {
        "prior": pin,
        "arms": registered(),
        "manifest": prior["manifest"],
        "method": version(),
    }


def run(
    panel: Path,
    reference: Path,
    protected: Path,
    root: Path,
    pin: str,
    workers: int,
    *,
    verify=False,
):
    if any(
        root.resolve().is_relative_to(x.resolve())
        or x.resolve().is_relative_to(root.resolve())
        for x in (panel, reference, protected)
    ):
        raise ValueError("Use an independent destination")
    prior, original, jobs = previous.load_lock(panel, reference, protected, pin)
    header = bind(prior, pin)
    origin = p.save(root / "origin.json", header, verify=verify)
    todo = [j for j in jobs if j.rep is not None]
    if verify:
        todo.reverse()
    rows = study.run_jobs(
        _one,
        todo,
        lambda j: (
            protected,
            root,
            original["jobs"][j.name],
            prior["jobs"][j.name],
            origin,
            verify,
        ),
        workers,
    )
    if version() != header["method"]:
        raise ValueError("Source changed during fitting")
    combined = joined(rows, prior, jobs)
    lock = header | {"jobs": combined, "origin": origin}
    ready = p.save(root / "training/ready.json", lock, verify=verify)
    path = root / "training/lock.json"
    if verify:
        if p.save(path, lock) != ready:
            raise ValueError("Inconsistent replay")
    elif path.exists():
        p.load(path, ready)
    return {
        "jobs": len(jobs),
        "models": sum(len(v["models"]) for v in combined.values()),
        "ready": ready,
        "training": ready if verify else None,
        "sha256": ids.sha(path) if verify else None,
    }


def load_lock(panel, reference, protected, root, pin):
    locked = p.load(root / "training/lock.json", pin)
    prior, original, jobs = previous.load_lock(
        panel, reference, protected, locked["prior"]
    )
    header = bind(prior, locked["prior"])
    origin = p.save(root / "origin.json", header, verify=True)
    p.load(root / "training/ready.json", pin)
    done = {}
    for j in jobs:
        if j.rep is None:
            continue
        key = j.name
        dest = root / "fits" / key
        item = locked["jobs"][key]
        work = p.load(dest / "work/continuation/complete.json", item["work"])
        setup = {
            "origin": origin,
            "routed": prior["jobs"][key]["models"][f"routed.s{j.rep}"],
            "job": j.bind(),
        }
        if (
            work["reservation"] != p.save(dest / "assignment.json", setup, verify=True)
            or work["result"]["assignment"] != work["reservation"]
        ):
            raise ValueError("Wrong replay assignment")
        done[key] = work["result"] | {"work": item["work"]}
    if locked != header | {"jobs": joined(done, prior, jobs), "origin": origin}:
        raise ValueError("Changed training lock")
    return locked, prior, original, jobs


def arguments(parser):
    for key in ("panel", "reference", "protected", "root"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    arguments(parser)
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
