"""Reopen only the two previous *training* archives. Retain both exact services."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import fit, inputs
from scripts.scratch_transfer import registry, training

from . import method, policy


def labels(reps):
    return sorted(f"{arm}.s{i}" for i in reps for arm in policy.ARMS)


def release(home, case, rep):
    ids.exact(case["models"], set(policy.ARMS))
    table = {k: {} for k in study.FIELDS}
    for key, record in case["models"].items():
        upstream.model(home, case, key)
        for column, value in study.FIELDS.items():
            table[column][key + "." + rep] = record[value]
    return table


def roster(public, prior, pin, code):
    prev = p.load(prior / "training/lock.json", pin)
    plan = p.load(prior / "plan.json", prev["plan"])
    packets = registry.cases(public, prev["manifest"])
    reps = plan["repetitions"]
    names = {f"{k}/s{i}" for k in packets for i in reps}
    if (
        not reps
        or prev["method"] != code["inherited"]
        or p.digest(plan["method"]) != prev["method"]
        or plan["manifest"] != prev["manifest"]
        or set(prev["jobs"]) != names
        or set(plan["assignments"]) != names
        or plan["packets"] != {key: study.assignment(r) for key, r in packets.items()}
        or prev["arms"] != study.labels(reps)
    ):
        raise ValueError("Incomplete earlier archive or changed method")
    jobs = []
    reg = {}
    for k in sorted(names):
        item = packets[k.split("/")[0]]
        packet, request = registry.public_paths(public, item)
        identity = registry.packet_identity(public, item)
        record = plan["assignments"][k]
        if record["input"] != identity or record["packet"] != packet.name:
            raise ValueError("Inputs differ from original run")
        entry = prev["jobs"][k]
        jobs.append(
            study.Job(
                k,
                packet,
                request,
                identity,
                prior / "jobs" / k,
                entry,
                {
                    "plan": prev["plan"],
                    "input": identity,
                    "assignment": k,
                    "prior": record["older"],
                },
            )
        )
        reg[k] = {"packet": packet.name, "input": identity, "older": entry["decision"]}
    return jobs, {
        "method": code,
        "manifest": prev["manifest"],
        "training": pin,
        "packets": plan["packets"],
        "repetitions": reps,
        "assignments": reg,
    }


def _job(args):
    item, root, plan, version, inherited, verify = args
    home = root / "jobs" / item.name
    config = {
        "plan": plan,
        "assignment": item.name,
        "input": item.inputs,
        "prior": item.entry["decision"],
    }
    rep = item.name.split("/")[1]

    def compute(checked):
        token = p.save(home / "start.json", config, verify=checked)
        problem = inputs.load(item.packet, item.request)
        if problem.identity != item.inputs or problem.records:
            raise ValueError("Different source or unexpected sketches")
        previous = p.load(item.source / "case.json", item.entry["decision"])
        if study.release(item.source, previous, rep) != {
            k: item.entry[k] for k in study.FIELDS
        }:
            raise ValueError("Foreign upstream receipt")
        base = study.incumbent(item)
        incumbent = upstream.model(item.source, previous, policy.PRIOR)
        result, record = policy.compare(
            problem,
            item.source,
            previous["completion"],
            inherited,
            base,
            incumbent,
            home,
            root / "attempts",
            version,
            verify=checked,
        )
        arms = {policy.PARENT: base, policy.PRIOR: incumbent, policy.PRIMARY: result}
        saved = {
            key: study.save_model(home, key, value, checked)
            for key, value in arms.items()
        }
        if (
            any(
                saved[a] != previous["models"][a] for a in (policy.PARENT, policy.PRIOR)
            )
            or inputs.fingerprint(item.packet, item.request) != item.inputs
        ):
            raise ValueError("Historical service or training data changed")
        case = {
            "registration": token,
            "inputs": item.inputs,
            "completion": record,
            "models": saved,
        }
        pin = p.save(home / "case.json", case, verify=checked)
        return {
            "decision": pin,
            "entry": token,
            "raw": p.sha(home / "case.json"),
            **release(home, case, rep),
        }

    receipt = training.timed(home, "study", config, compute, verify)
    return item.name, receipt["result"] | {"work": receipt["receipt"]}


def run(
    public: Path, prior: Path, root: Path, prior_pin: str, *, workers=1, verify=False
):
    if not 1 <= workers <= 4 or any(
        root.resolve().is_relative_to(k.resolve())
        or k.resolve().is_relative_to(root.resolve())
        for k in (public, prior)
    ):
        raise ValueError("Need disjoint outputs with one to four workers")
    fit.workspace(public, root, verify, "training/lock.json")
    code = method.version()
    jobs, reg = roster(public, prior, prior_pin, code)
    tag = p.save(root / "plan.json", reg, verify=verify)
    version = p.digest(code)
    tasks = [
        (j, root, tag, version, code["inherited"], verify)
        for j in jobs[:: -1 if verify else 1]
    ]
    if workers == 1:
        results = dict(map(_job, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            results = dict(pool.map(_job, tasks))
    if (
        set(results) != set(reg["assignments"])
        or method.version() != code
        or p.load(root / "plan.json", tag) != reg
        or p.sha(public / "manifest.json") != reg["manifest"]
        or p.load(prior / "training/lock.json", prior_pin)["manifest"]
        != reg["manifest"]
    ):
        raise ValueError("Training inputs changed or partial results")
    body = {
        "plan": tag,
        "manifest": reg["manifest"],
        "method": version,
        "arms": labels(reg["repetitions"]),
        "jobs": results,
    }
    path = root / "training/lock.json"
    seal = p.save(path, body, verify=verify)
    return {
        "artifact": seal,
        "sha256": p.sha(path),
        "code": version,
        "jobs": len(jobs),
        "reverse": verify,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    for k in ("public", "prior", "root", "prior-pin"):
        parser.add_argument("--" + k, type=str if k == "prior-pin" else Path)
    args = vars(parser.parse_args())
    if args.pop("identity"):
        print(p.encode(method.version()).decode())
        return
    if not all(args[k] for k in ("public", "prior", "root", "prior_pin")):
        parser.error("Supply both inputs, training pin and separate output")
    print(p.encode(run(**args)).decode())


if __name__ == "__main__":
    main()
