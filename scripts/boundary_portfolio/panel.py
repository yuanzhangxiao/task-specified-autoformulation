"""Use only the four sealed training services and their own assignment's evidence."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import study
from scripts.information_revision import upstream
from scripts.joint_admission import panel as prior_panel
from scripts.joint_admission import policy as original
from scripts.model_discovery import fit, inputs
from scripts.scratch_transfer import registry, training

from . import choose, method


def roster(public, prior, pin, code):
    if not registry.HEX.fullmatch(pin):
        raise ValueError("Need upstream training identity")
    lock = p.load(prior / "training/lock.json", pin)
    plan = p.load(prior / "plan.json", lock["plan"])
    posted = registry.cases(public, lock["manifest"])
    reps = plan["repetitions"]
    names = {f"{s}/s{i}" for s in posted for i in reps}
    if (
        not reps
        or len(reps) != len(set(reps))
        or lock["method"] != code["inherited"]
        or p.digest(plan["method"]) != lock["method"]
        or lock["manifest"] != plan["manifest"]
        or set(plan["assignments"]) != names
        or set(lock["jobs"]) != names
        or prior_panel.labels(reps) != lock["arms"]
        or plan["packets"] != {k: study.assignment(v) for k, v in posted.items()}
    ):
        raise ValueError("Unexpected training scope or method")
    jobs = []
    assignments = {}
    for name in sorted(names):
        meta = posted[name.split("/")[0]]
        packet, request = registry.public_paths(public, meta)
        ident = registry.packet_identity(public, meta)
        a = plan["assignments"][name]
        if a["input"] != ident or packet.name != a["packet"]:
            raise ValueError("Different training packet")
        entry = lock["jobs"][name]
        config = {
            "plan": lock["plan"],
            "assignment": name,
            "input": ident,
            "prior": a["older"],
        }
        jobs.append(
            study.Job(
                name, packet, request, ident, prior / "jobs" / name, entry, config
            )
        )
        assignments[name] = {
            "input": ident,
            "packet": packet.name,
            "older": entry["decision"],
        }
    return jobs, {**plan, "training": pin, "assignments": assignments, "method": code}


def inherited(j):
    case = p.load(j.source / "case.json", j.entry["decision"])
    table = prior_panel.release(j.source, case, j.name.split("/")[1])
    if (
        table | j.entry != j.entry
        or p.sha(j.source / "case.json") != j.entry["raw"]
        or case["registration"] != j.entry["entry"]
        or p.load(j.source / "start.json", j.entry["entry"]) != j.start
        or case["inputs"] != j.inputs
    ):
        raise ValueError("Changed upstream training record")
    return case, {k: upstream.model(j.source, case, k) for k in original.ARMS}


def labels(reps):
    return sorted(f"{arm}.s{i}" for i in reps for arm in choose.ARMS)


def release(home, case, rep):
    ids.exact(case["models"], set(choose.ARMS))
    table = {k: {} for k in study.FIELDS}
    for key, record in case["models"].items():
        upstream.model(home, case, key)
        for column, value in study.FIELDS.items():
            table[column][key + "." + rep] = record[value]
    return table


def _job(args):
    item, root, plan, verify = args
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
        previous, services = inherited(item)
        arms, record = choose.apply(problem, services, previous["completion"])
        saved = {
            key: study.save_model(home, key, v, checked) for key, v in arms.items()
        }
        if (
            any(saved[k] != previous["models"][k] for k in choose.COPIED)
            or inputs.fingerprint(item.packet, item.request) != item.inputs
        ):
            raise ValueError("Earlier service or training packet changed")
        case = {
            "registration": token,
            "inputs": item.inputs,
            "previous": item.entry["decision"],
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
    root: Path,
    prior_pin: str,
    *,
    workers=1,
    verify=False,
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
    tasks = [(j, root, tag, verify) for j in jobs[:: -1 if verify else 1]]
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
        parser.error("Supply all inputs, training pin and separate output")
    print(p.encode(run(**args)).decode())


if __name__ == "__main__":
    main()
