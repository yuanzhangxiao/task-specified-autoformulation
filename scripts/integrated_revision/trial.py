"""Run all matched local interventions from a single pinned training archive."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.robust_transfer import backup
from scripts.scratch_transfer import training

from . import archive, local, passive


def sources():
    """Pin each stage through its dependency closure, independently of reporting."""
    names = (
        "__init__",
        "admission",
        "checks",
        "edits",
        "intervals",
        "ranking",
        "recovery",
        "local",
        "ports",
        "resolution",
        "trial",
        "waveforms",
    )
    return {
        "passive": p.digest(passive.sources()),
        "active": {s: ids.sha(Path(__file__).with_name(s + ".py")) for s in names},
    }


def _one(args):
    s, root, plan, passive_ref, verify = args
    folder = root / "jobs" / s.name
    reg = {
        "registration": plan,
        "job": s.name,
        "pins": p.digest(s.pins),
        "passive": passive_ref,
    }

    def run(cached):
        a = archive.current(s)
        matched = local.matched(
            folder,
            p.digest(reg),
            a.before,
            a.final["panel"],
            a.final["numeric"],
            a.reference,
            verify=cached,
        )
        roster = folder / "receipt.json"
        summary = locks.plain(
            reg
            | matched
            | {
                "history": a.seals,
                "input": s.identity,
                "packet": s.packet.name,
                "routed": backup.name(a.before.point),
            }
        )
        pin = p.save(roster, summary, verify=cached)
        return {"decision": pin}

    clock = training.timed(folder, "matched", reg, run, verify)
    return s.name, clock["result"] | {"time": clock["receipt"]}


def authenticated(folder, receipt, arm):
    tag = folder / "arms" / arm
    d = p.load(tag / "decision.json", receipt["arms"][arm])
    if d["policy"] != arm or d["plan"] != receipt["plan"]:
        raise ValueError("Changed policy or numerical plan")
    m = p.load(tag / "model.json", d["model"])
    if (
        m["primary"] != d["primary"]
        or m["supported"] != d["supported"]
        or backup.verify(m) != d["alternatives"]
    ):
        raise ValueError("Mismatched deployment policy")
    slots = [p.load(tag / f"slot-{i}.json", pin) for i, pin in enumerate(d["slots"])]
    if d["work"] != local.totals(slots) or len(slots) > 3:
        raise ValueError("Unaccounted effort")
    return d, m, slots


def summary(home, receipt):
    """Detect any mismatched start, extra solver call, or undeclared intervention."""
    if set(receipt["arms"]) != set(local.ARMS):
        raise ValueError("Missing arm")
    plan = p.load(home / "starts.json", receipt["plan"])
    seen = {}
    output = {}
    for arm in local.ARMS:
        d, m, slots = authenticated(home, receipt, arm)
        starts = [v["seed"] for v in slots]
        if not plan["search"]["seeds"] or arm in {
            "reference",
            "numerical",
            "numerical_fine",
        }:
            intended = plan["original"]
        else:
            intended = ([plan["reserved"]["seed"]] if plan["reserved"] else []) + plan[
                "search"
            ]["seeds"]
        if starts != intended:
            raise ValueError("Changed menu or optimizer initialization")
        if arm.endswith("_fine") and (
            [v["receipt"] for v in slots] != output[arm[:-5]]["fits"]
        ):
            raise ValueError("Refinement altered a fit")
        for v in slots:
            if not v["original"]:
                cached = ids.read(home / "fits" / (v["stamp"] + ".json"), v["receipt"])
                if cached["plan"] != v["stamp"] or cached["work"] != v["work"]:
                    raise ValueError("Inconsistent solver receipt")
                seen[v["receipt"]] = v
        point = m["selected"]
        output[arm] = {
            "primary": d["primary"],
            "supported": d["supported"],
            "loss": point["result"]["loss"] if point else None,
            "decision": d["evidence"]["decision"],
            "active_missing": d["evidence"].get("inactive_only"),
            "work": d["work"],
            "fits": [v["receipt"] for v in slots],
        }
        if not plan["search"]["seeds"] and output[arm] != output["reference"]:
            raise ValueError("Intervention without evidence")
    return output, local.totals(list(seen.values()))


def run(
    public,
    base,
    routed,
    primary,
    pin,
    passive_root,
    passive_pin,
    root,
    workers=1,
    *,
    verify=False,
):
    if not 1 <= workers <= 8 or any(
        root.resolve().is_relative_to(v.resolve()) or root.is_symlink()
        for v in (public, base, routed, primary, passive_root)
    ):
        raise ValueError("Choose a separate bounded run")
    jobs = archive.assignments(public, base, routed, primary, pin)
    proved = p.load(passive_root / "report.json", passive_pin)
    info = p.load(passive_root / "plan.json", proved["plan"])
    if info != {"method": passive.sources(), "training": pin} or set(
        proved["jobs"]
    ) != {s.name for s in jobs}:
        raise ValueError("Passive verification does not match input")
    for s in jobs:
        check = p.load(
            passive_root / "cases" / (s.name + ".json"), proved["jobs"][s.name]
        )
        if (
            check["pins"] != p.digest(s.pins)
            or not check["result"]["unchanged"]
            or check["plan"] != proved["plan"]
            or check["job"] != s.name
        ):
            raise ValueError("Missing passive replay")
    code = sources()
    registration = p.save(
        root / "registration.json",
        {
            "code": code,
            "history": pin,
            "passive": passive_pin,
            "arms": list(local.ARMS),
        },
        verify=verify,
    )
    todo = [
        (s, root, registration, proved["jobs"][s.name], verify)
        for s in jobs[:: -1 if verify else 1]
    ]
    with ProcessPoolExecutor(workers) as pool:
        tasks = dict(pool.map(_one, todo))
    counts = Counter()
    expenses = Counter()
    for s in jobs:
        folder = root / "jobs" / s.name
        result = p.load(folder / "receipt.json", tasks[s.name]["decision"])
        d, w = summary(folder, result)
        if (
            d["reference"]["primary"]
            != s.pins["primary"]["combined." + s.name.split("/")[-1]]
        ):
            raise ValueError("Reference differs from passive execution")
        counts[result["action"]] += 1
        expenses.update({k: w[k] for k in ("slots", "calls", "audits")})
    if len(tasks) != len(jobs) or sources() != code:
        raise ValueError("Missing job or method changed")
    report = {
        "registration": registration,
        "tasks": tasks,
        "actions": dict(counts),
        "new_physical_optimizations": dict(expenses),
    }
    return (
        p.save(root / "lock.json", report, verify=verify),
        dict(counts),
        dict(expenses),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "public",
        "base",
        "routed",
        "primary",
        "pin",
        "passive-root",
        "passive-pin",
        "root",
    ):
        parser.add_argument(
            "--" + key, type=str if key.endswith("pin") else Path, required=True
        )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
