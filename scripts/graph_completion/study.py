"""Complete previously fitted services using public training records alone."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.information_revision import upstream
from scripts.model_discovery import fit, inputs
from scripts.robust_transfer import backup
from scripts.scratch_transfer import registry, training

from . import method, selector

FIELDS = {
    "models": "model",
    "primary": "primary",
    "replacements": "alternatives",
    "supported": "supported",
}


@dataclass(frozen=True)
class Job:
    name: str
    packet: Path
    request: Path
    inputs: dict
    source: Path
    entry: dict
    start: dict


def save_model(home: Path, label: str, model: dict, verify: bool) -> dict:
    path = home / "models" / (label + ".json")
    return {
        "model": p.save(path, model, verify=verify),
        "sha256": p.sha(path),
        "primary": model["primary"],
        "alternatives": backup.verify(model),
        "supported": model["supported"],
        "factor": (model["selected"] or {}).get("result", {}).get("factor", 1),
    }


def release(home: Path, case: dict, rep: str) -> dict:
    ids.exact(case["models"], set(selector.ARMS))
    out = {k: {} for k in FIELDS}
    for arm, record in case["models"].items():
        upstream.model(home, case, arm)
        for key, field in FIELDS.items():
            out[key][arm + "." + rep] = record[field]
    return out


def assignment(item: dict) -> dict:
    """Only the schedule hash can change after training."""
    return item | {
        "sha256": {k: v for k, v in item["sha256"].items() if k != "schedules"}
    }


def jobs(public: Path, prior: Path, pin: str, code: dict):
    """Validate the entire original roster. Never list scheduled requests."""
    if not registry.HEX.fullmatch(pin):
        raise ValueError("Need the original training lock")
    lock = p.load(prior / "training/lock.json", pin)
    plan = p.load(prior / "plan.json", lock["plan"])
    posted = registry.cases(public, lock["manifest"])
    reps = list(registry.REPS) if plan["training"] else [0]
    expected = {f"{s}/s{i}" for s in posted for i in reps}
    if (
        set(lock["jobs"]) != expected
        or set(plan["assignments"]) != expected
        or plan["manifest"] != lock["manifest"]
        or p.digest(plan["method"]) != lock["method"]
        or not method.compatible(lock["method"], code["inherited"])
    ):
        raise ValueError("Changed archive, roster or method")
    roster = []
    for key, item in posted.items():
        packet, request = registry.public_paths(public, item)
        actual = registry.packet_identity(public, item)
        for i in reps:
            name = f"{key}/s{i}"
            a = plan["assignments"][name]
            if a["input"] != actual or a["packet"] != packet.name:
                raise ValueError("Unmatched training packet")
            start = {
                "assignment": name,
                "input": actual,
                "plan": lock["plan"],
                "prior": a["older"],
            }
            roster.append(
                Job(
                    name,
                    packet,
                    request,
                    actual,
                    prior / "jobs" / name,
                    lock["jobs"][name],
                    start,
                )
            )
    reg = {
        "manifest": lock["manifest"],
        "packets": {k: assignment(v) for k, v in posted.items()},
        "method": code,
        "training": pin,
        "repetitions": reps,
        "assignments": {
            j.name: {
                "packet": j.packet.name,
                "input": j.inputs,
                "older": j.entry["decision"],
            }
            for j in roster
        },
    }
    return roster, reg


def incumbent(j: Job) -> dict:
    """Bind full service identity, including every reserved route and its order."""
    case = p.load(j.source / "case.json", j.entry["decision"])
    earlier = p.load(j.source / "start.json", j.entry["entry"])
    key = selector.BASE
    arm = key + "." + j.name.split("/")[1]
    if (
        earlier != j.start
        or case["registration"] != j.entry["entry"]
        or case["inputs"] != j.inputs
        or p.sha(j.source / "case.json") != j.entry["raw"]
        or any(j.entry[k][arm] != case["models"][key][v] for k, v in FIELDS.items())
    ):
        raise ValueError("Prior assignment or model changed")
    return upstream.model(j.source, case, key)


def _job(args):
    j, root, plan, digest, verify = args
    home = root / "jobs" / j.name
    config = {
        "plan": plan,
        "assignment": j.name,
        "input": j.inputs,
        "prior": j.entry["decision"],
    }

    def calculate(checked):
        entry = p.save(home / "start.json", config, verify=checked)
        problem = inputs.load(j.packet, j.request)
        if problem.identity != j.inputs or problem.records:
            raise ValueError("Foreign data or sketches")
        before = incumbent(j)
        policies, record = selector.compare(
            problem, before, home, root / "attempts", digest, verify=checked
        )
        if (
            policies[selector.BASE] != before
            or inputs.fingerprint(j.packet, j.request) != j.inputs
        ):
            raise ValueError("Service or training data changed")
        case = {
            "registration": entry,
            "inputs": j.inputs,
            "completion": record,
            "models": {k: save_model(home, k, m, checked) for k, m in policies.items()},
        }
        pin = p.save(home / "case.json", case, verify=checked)
        return {
            "entry": entry,
            "decision": pin,
            "raw": p.sha(home / "case.json"),
            **release(home, case, j.name.split("/")[1]),
        }

    work = training.timed(home, "study", config, calculate, verify)
    return j.name, work["result"] | {"work": work["receipt"]}


def labels(repetitions):
    return sorted(f"{k}.s{i}" for i in repetitions for k in selector.ARMS)


def run(
    public: Path, prior: Path, prior_pin: str, root: Path, workers=1, *, verify=False
):
    """Report wall effort independently. Traverse in reverse for locked replay."""
    if not 1 <= workers <= 4 or any(
        root.resolve().is_relative_to(s.resolve())
        or s.resolve().is_relative_to(root.resolve())
        for s in (public, prior)
    ):
        raise ValueError("Use disjoint input and output folders and 1 to 4 workers")
    fit.workspace(public, root, verify, "training/lock.json")
    code = method.version()
    roster, reg = jobs(public, prior, prior_pin, code)
    pin = p.save(root / "plan.json", reg, verify=verify)
    digest = p.digest(code)
    tasks = [(j, root, pin, digest, verify) for j in roster[:: -1 if verify else 1]]
    if workers == 1:
        records = dict(map(_job, tasks))
    else:
        with ProcessPoolExecutor(workers) as pool:
            records = dict(pool.map(_job, tasks))
    if (
        len(records) != len(roster)
        or method.version() != code
        or ids.sha(public / "manifest.json") != reg["manifest"]
        or p.load(root / "plan.json", pin) != reg
        or p.load(prior / "training/lock.json", prior_pin)["manifest"]
        != reg["manifest"]
    ):
        raise ValueError("Partial panel or changed source")
    saved = {
        "plan": pin,
        "manifest": reg["manifest"],
        "method": digest,
        "arms": labels(reg["repetitions"]),
        "jobs": records,
    }
    dest = root / "training/lock.json"
    seal = p.save(dest, saved, verify=verify)
    return {
        "artifact": seal,
        "sha256": p.sha(dest),
        "jobs": len(records),
        "code": digest,
        "reverse": verify,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--identity", action="store_true")
    for k in ("public", "prior", "root", "prior-pin"):
        parser.add_argument("--" + k, type=str if k == "prior-pin" else Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = vars(parser.parse_args())
    if args.pop("identity"):
        print(p.encode(method.version()).decode())
        return
    if not all(args[k] for k in ("public", "prior", "prior_pin", "root")):
        parser.error("Provide --public --prior --prior-pin --root")
    print(p.encode(run(**args)).decode())


if __name__ == "__main__":
    main()
