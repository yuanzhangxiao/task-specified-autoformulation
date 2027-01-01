"""Train on a registered panel without access to schedules or answers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import fit, inputs
from scripts.robust_transfer import backup
from scripts.scratch_transfer import registry, training

from . import archive, catalogue, experiment, initial, method, trial


@dataclass(frozen=True)
class Job:
    name: str
    packet: Path
    request: Path
    inputs: dict
    old: archive.Sequence | None = None
    folder: Path | None = None
    local: str | None = None


def jobs(
    public,
    manifest,
    *,
    base=None,
    routed=None,
    primary=None,
    pin=None,
    previous=None,
    previous_pin=None,
):
    """Use only the declared public training files. Hashes of future data are opaque."""
    posted = registry.cases(public, manifest)
    paths = {key: registry.public_paths(public, item) for key, item in posted.items()}
    history = (base, routed, primary, pin, previous, previous_pin)
    if all(v is None for v in history):
        return [
            Job(k + "/s0", *paths[k], registry.packet_identity(public, item))
            for k, item in posted.items()
        ]
    if any(v is None for v in history):
        raise ValueError("Partial original assignment")
    lock = p.load(previous / "lock.json", previous_pin)
    reg = p.load(previous / "registration.json", lock["registration"])
    expected = {**trial.sources()}
    if (
        {k: v for k, v in reg["code"].items() if k != "recheck"} != expected
        or reg["history"] != pin
        or p.load(primary / "training/lock.json", pin)["manifest"] != manifest
    ):
        raise ValueError("Different model, panel or archive method")
    all_jobs = archive.assignments(public, base, routed, primary, pin)
    if set(lock["tasks"]) != {s.name for s in all_jobs}:
        raise ValueError("Different prior study roster")
    return [
        Job(
            s.name,
            s.packet,
            s.request,
            s.identity,
            s,
            previous / "jobs" / s.name,
            lock["tasks"][s.name]["decision"],
        )
        for s in all_jobs
    ]


def origin(j):
    """Recover the initial hypotheses without any cross-assignment comparisons."""
    if j.old is None:
        problem = inputs.load(j.packet, j.request)
        if problem.records or problem.identity != j.inputs:
            raise ValueError("Need a clean public task")
        return problem, catalogue.build(problem), None, None
    s = j.old
    a = archive.current(s)
    problem = catalogue.historical(s, a.before, a.base)
    menu = catalogue.build(problem)
    old = initial.bind(s, a, menu)
    summary = p.load(j.folder / "receipt.json", j.local)
    if (
        summary["history"] != a.seals
        or summary["input"] != problem.identity
        or summary["job"] != j.name
        or summary["pins"] != p.digest(s.pins)
        or summary["routed"] != backup.name(a.before.point)
    ):
        raise ValueError("Substituted parent or assignment")
    return problem, menu, old, (j.folder, summary)


def model(home, data, arm):
    row = data["models"][arm]
    path = home / "models" / (arm + ".json")
    m = p.load(path, row["model"])
    if (
        ids.sha(path) != row["sha256"]
        or m["primary"] != row["primary"]
        or backup.verify(m) != row["alternatives"]
        or m["supported"] != row["supported"]
        or row["factor"] != (m["selected"] or {}).get("result", {}).get("factor", 1)
    ):
        raise ValueError("Selected route or forecast service changed")
    return m


def release(home, case, rep):
    """Supply the same model and service identity fields as the prior panel."""
    keys = {
        "models": "model",
        "primary": "primary",
        "replacements": "alternatives",
        "supported": "supported",
    }
    result = {k: {} for k in keys}
    ids.exact(case["models"], set(experiment.ALL))
    for label in experiment.ALL:
        model(home, case, label)
        arm = f"{label}.{rep}"
        for key, field in keys.items():
            result[key][arm] = case["models"][label][field]
    return result


def _job(args):
    j, root, plan, verify = args
    home = root / "jobs" / j.name
    config = {"plan": plan, "assignment": j.name, "input": j.inputs, "prior": j.local}

    def calculate(checked):
        stage = p.save(home / "start.json", config, verify=checked)
        problem, slate, original, local = origin(j)
        pin = experiment.calculate(
            problem,
            home,
            stage,
            slate,
            original=original,
            prior_local=local,
            verify=checked,
        )
        case = p.load(home / "case.json", pin)
        if (
            case["registration"] != stage
            or case["inputs"] != j.inputs
            or inputs.fingerprint(j.packet, j.request) != j.inputs
        ):
            raise ValueError("Inputs changed during fitting")
        export = release(home, case, j.name.split("/")[1])
        return {
            "decision": pin,
            "raw": p.sha(home / "case.json"),
            "entry": stage,
            **export,
        }

    timed = training.timed(home, "study", config, calculate, verify)
    return j.name, timed["result"] | {"work": timed["receipt"]}


def run(public, manifest, root, workers=1, *, verify=False, **history):
    if not 1 <= workers <= 8 or any(
        root.resolve().is_relative_to(path.resolve())
        for path in (public, *history.values())
        if isinstance(path, Path)
    ):
        raise ValueError("Separate the study output from all sources")
    fit.workspace(public, root, False, "")
    roster = jobs(public, manifest, **history)
    code = method.version()
    plan = p.save(
        root / "plan.json",
        {
            "method": code,
            "manifest": manifest,
            "assignments": {
                j.name: {"packet": j.packet.name, "input": j.inputs, "older": j.local}
                for j in roster
            },
            "previous": history.get("previous_pin"),
            "training": history.get("pin"),
        },
        verify=verify,
    )
    tasklist = [(j, root, plan, verify) for j in roster[:: -1 if verify else 1]]
    with ProcessPoolExecutor(workers) as workers_pool:
        entries = dict(workers_pool.map(_job, tasklist))
    if (
        len(entries) != len(roster)
        or code != method.version()
        or ids.sha(public / "manifest.json") != manifest
    ):
        raise ValueError("Partial panel or changed method")
    arms = sorted({label for j in entries.values() for label in j["models"]})
    expected = sorted(
        f"{k}.s{i}"
        for k in experiment.ALL
        for i in (registry.REPS if history.get("pin") else [0])
    )
    if arms != expected or any(
        sorted(
            a for j, v in entries.items() if j.split("/")[0] == key for a in v["models"]
        )
        != expected
        for key in {j.split("/")[0] for j in entries}
    ):
        raise ValueError("Partial or duplicate assignment")
    body = {
        "plan": plan,
        "method": p.digest(code),
        "manifest": manifest,
        "arms": arms,
        "jobs": entries,
    }
    dest = root / "training/lock.json"
    pin = p.save(dest, body, verify=verify)
    return {
        "digest": pin,
        "raw": p.sha(dest),
        "jobs": len(entries),
        "code": p.digest(code),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    for v in (
        "public",
        "manifest",
        "root",
        "base",
        "routed",
        "primary",
        "pin",
        "previous",
        "previous-pin",
    ):
        parser.add_argument(
            "--" + v, type=str if v.endswith("pin") or v == "manifest" else Path
        )
    args = vars(parser.parse_args())
    if args.pop("identity"):
        print(p.digest(method.version()))
        return
    if not all(args[k] for k in ("public", "manifest", "root")):
        parser.error("Specify --public, --manifest and --root")
    print(run(**args))


if __name__ == "__main__":
    main()
