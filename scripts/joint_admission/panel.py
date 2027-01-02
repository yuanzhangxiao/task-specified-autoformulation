"""Reopen sealed training receipts. Keep every comparison and fallback."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.model_discovery import fit, inputs
from scripts.scratch_transfer import training

from . import history, method, policy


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


def _job(args):
    (item, src), root, plan, version, verify = args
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
            raise ValueError("Changed problem or unexpected sketches")
        parent, incumbent, completion, folder = src.read(item)
        arms, record = policy.compare(
            problem,
            folder,
            completion,
            src.completion,
            parent,
            incumbent,
            home,
            root / "attempts",
            version,
            verify=checked,
        )
        saved = {
            key: study.save_model(home, key, v, checked) for key, v in arms.items()
        }
        previous = p.load(item.source / "case.json", item.entry["decision"])
        if (
            saved[policy.PRIOR] != previous["models"][policy.PRIOR]
            or inputs.fingerprint(item.packet, item.request) != item.inputs
        ):
            raise ValueError("Earlier service or training packet changed")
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
    public: Path,
    prior: Path,
    earlier: Path,
    root: Path,
    prior_pin: str,
    *,
    workers=1,
    verify=False,
):
    if not 1 <= workers <= 4 or any(
        root.resolve().is_relative_to(k.resolve())
        or k.resolve().is_relative_to(root.resolve())
        for k in (public, prior, earlier)
    ):
        raise ValueError("Need disjoint outputs with one to four workers")
    fit.workspace(public, root, verify, "training/lock.json")
    code = method.version()
    jobs, reg = history.roster(public, prior, earlier, prior_pin, code)
    tag = p.save(root / "plan.json", reg, verify=verify)
    version = p.digest(code)
    tasks = [(j, root, tag, version, verify) for j in jobs[:: -1 if verify else 1]]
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
    for k in ("public", "prior", "earlier", "root", "prior-pin"):
        parser.add_argument("--" + k, type=str if k == "prior-pin" else Path)
    args = vars(parser.parse_args())
    if args.pop("identity"):
        print(p.encode(method.version()).decode())
        return
    if not all(args[k] for k in ("public", "prior", "earlier", "root", "prior_pin")):
        parser.error("Supply all inputs, training pin and separate output")
    print(p.encode(run(**args)).decode())


if __name__ == "__main__":
    main()
