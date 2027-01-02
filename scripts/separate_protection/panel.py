"""Run the same continuation after a sealed service or after fresh construction."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scripts.boundary_portfolio import continue_panel
from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import fit, inputs
from scripts.scratch_transfer import registry, training

from . import method, origin, policy


@dataclass(frozen=True)
class Assignment:
    name: str
    packet: Path
    request: Path
    inputs: dict
    earlier: tuple | None = None


def labels(reps):
    return sorted(f"{arm}.s{i}" for arm in policy.ARMS for i in reps)


def release(home: Path, case: dict, rep: str) -> dict:
    ids.exact(case["models"], set(policy.ARMS))
    table = {k: {} for k in study.FIELDS}
    for key, record in case["models"].items():
        upstream.model(home, case, key)
        for column, value in study.FIELDS.items():
            table[column][key + "." + rep] = record[value]
    return table


def roster(public: Path, pin: str, earlier, code):
    if earlier:
        items, plan = continue_panel.seat(public, *earlier, pin, code)
        jobs = [
            Assignment(j.name, j.packet, j.request, j.inputs, item)
            for item in items
            for j in (item[0],)
        ]
        return jobs, plan
    posted = registry.cases(public, pin)
    jobs, assignments = [], {}
    for label, record in posted.items():
        name = label + "/s0"
        packet, request = registry.public_paths(public, record)
        ident = registry.packet_identity(public, record)
        jobs.append(Assignment(name, packet, request, ident))
        assignments[name] = {"packet": packet.name, "input": ident, "older": None}
    return jobs, {
        "method": code,
        "repetitions": [0],
        "manifest": pin,
        "training": None,
        "assignments": assignments,
        "packets": {k: study.assignment(r) for k, r in posted.items()},
    }


def _job(args):
    job, plan, root, version, verify = args
    home = root / "jobs" / job.name
    prev = job.earlier[2]["decision"] if job.earlier else None
    spec = {
        "plan": plan,
        "assignment": job.name,
        "input": job.inputs,
        "prior": prev,
    }

    def compute(check):
        entry = p.save(home / "start.json", spec, verify=check)
        problem = inputs.load(job.packet, job.request)
        origin.require(not problem.records and problem.identity == job.inputs)
        if job.earlier is None:
            start = origin.from_scratch(
                problem, job.packet, job.request, home / "construction", check
            )
        else:
            start = origin.archived(problem, job.earlier)
        if not isinstance(start, origin.Initial) or (prev and prev != start.lock):
            raise ValueError("Missing or unverified prior")
        services, info = policy.apply(
            problem,
            start.service,
            root / "attempts",
            version,
            history=start.history,
            verify=check,
        )
        saved = {k: study.save_model(home, k, v, check) for k, v in services.items()}
        origin.require(
            inputs.fingerprint(job.packet, job.request) == job.inputs
            and saved[policy.PRIOR]["model"] == p.digest(start.service)
        )
        body = {
            "previous": start.lock,
            "registration": entry,
            "inputs": job.inputs,
            "models": saved,
            "completion": info,
            "inherited_work": start.charges,
        }
        pin = p.save(home / "case.json", body, verify=check)
        return {
            "entry": entry,
            "decision": pin,
            "raw": p.sha(home / "case.json"),
            **release(home, body, job.name.split("/")[1]),
        }

    work = training.timed(home, "study", spec, compute, verify)
    return job.name, work["result"] | {"work": work["receipt"]}


def run(
    public: Path,
    pin: str,
    root: Path,
    *,
    prior=None,
    joint=None,
    guarded=None,
    earlier=None,
    workers: int = 1,
    verify=False,
):
    paths = (prior, joint, guarded, earlier)
    if (
        not 1 <= workers <= 4
        or (any(paths) and not all(paths))
        or any(
            root.resolve().is_relative_to(x.resolve())
            or x.resolve().is_relative_to(root.resolve())
            for x in (public, *paths)
            if x is not None
        )
    ):
        raise ValueError("Require disjoint training and output, and complete history")
    fit.workspace(public, root, verify, "training/lock.json")
    code = method.version()
    jobs, spec = roster(public, pin, paths if prior else None, code)
    plan = p.save(root / "plan.json", spec, verify=verify)
    stamp = p.digest(code)
    tasks = [(j, plan, root, stamp, verify) for j in jobs[:: -1 if verify else 1]]
    if workers == 1:
        result = dict(map(_job, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            result = dict(pool.map(_job, tasks))
    origin.require(
        spec == p.load(root / "plan.json", plan)
        and set(result) == set(spec["assignments"])
        and code == method.version()
        and p.sha(public / "manifest.json") == spec["manifest"]
    )
    path = root / "training/lock.json"
    digest = p.save(
        path,
        {
            "manifest": spec["manifest"],
            "plan": plan,
            "method": stamp,
            "jobs": result,
            "arms": labels(spec["repetitions"]),
        },
        verify=verify,
    )
    return {
        "artifact": digest,
        "sha256": p.sha(path),
        "code": stamp,
        "jobs": len(result),
        "reverse": verify,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pin")
    for name in ("public", "root", "prior", "joint", "guarded", "earlier"):
        parser.add_argument("--" + name, type=Path)
    args = vars(parser.parse_args())
    if args.pop("identity"):
        print(p.digest(method.version()))
        return
    if not all(args[k] for k in ("public", "root", "pin")):
        parser.error("Specify --public, --root and --pin")
    print(p.encode(run(**args)).decode())


if __name__ == "__main__":
    main()
