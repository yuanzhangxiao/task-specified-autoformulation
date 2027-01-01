"""Recount training evidence independently of any submitted forecast or answer."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import inputs
from scripts.robust_transfer import backup
from scripts.scratch_transfer import registry

from . import catalogue, local, masked, method, trial, upstream
from .intervals import Intervals


def _stage(x):
    return {
        k: x.get(k) for k in ("decision", "loss", "silent_despite_path", "grade")
    } | {"missing": x.get("declared", {}).get("missing_pairs")}


def _contribution(row):
    """Show both disqualifying issues and the fixed-coefficient change."""
    return {
        "admitted": row.get("admissible"),
        "slot": row.get("slot"),
        "held": row.get("held", []),
        "loss": row["result"].get("loss"),
        "issues": row["result"].get("issues"),
        "reasons": row.get("reasons", []),
        "removal": row.get("ablation", []),
        "precision": [
            [step["factor"], step["issues"]] for step in row.get("refinement", [])
        ],
        "vetoes": [k for g in row.get("guards", []) for k in g["lost"]],
    }


def _slot(v):
    link = v["seed"].get("link") or {}
    return {
        "slot": v["slot"],
        "work": v["work"],
        "method": v.get("method"),
        "progress": v.get("progress"),
        "stamp": v["stamp"],
        "original": v["original"],
        "seed": p.digest(v["seed"]),
        "link": link,
        "checks": [_contribution(x) for x in v.get("checkpoints", [])],
        "admitted": v.get("admissible"),
        "reasons": v.get("reasons", []),
    }


def _arm(ev, case, home, label, path, local_summary, cache):
    row = case["models"][label]
    source = row["source"]
    d, m, slots = trial.authenticated(path, local_summary, source)
    if (
        m != upstream.model(home, case, label)
        or row["stage"] != p.digest(d)
        or d["work"] != row["work"]
        or d["evidence"]["decision"] != row["evidence"]
        or [v["receipt"] for v in slots] != row["receipts"]
    ):
        raise ValueError("Cross-assignment substitution")
    audit = d["evidence"]
    point = m["selected"]
    if point and (point["result"]["issues"] or point["result"].get("loss") is None):
        raise ValueError("Ineligible record")
    identity = backup.identity(point) if point else None
    if identity not in cache:
        cache[identity] = masked.study(ev, point)
    proof = cache[identity]
    result = point["result"] if point else {}
    witnesses = audit.get("whole") or {}
    return {
        "primary": m["primary"],
        "identity": identity,
        "support": m["supported"],
        "chosen": point.get("slot") if point else None,
        "origin": point.get("source") if point else None,
        "variables": len(result.get("theta", [])),
        "loss": result.get("loss"),
        "factor": row["factor"],
        "scope": _stage(audit),
        "dormant": audit.get("inactive_only"),
        "declared": audit.get("declared"),
        "conditional": proof,
        "work": d["work"],
        "contrast": audit.get("focus"),
        "all_energy": witnesses.get("energy_recovered"),
        "silent": [
            [v["output"], v["left"], v["right"]]
            for v in witnesses.get("pairs", [])
            if not v["visible"]
        ],
        "removal": point.get("ablation", []) if point else [],
        "slots": [_slot(v) for v in slots],
    }


def _initial(home, receipt):
    menu = p.load(home / "menu.json", receipt["menu"])
    streams = {}
    for name, line in menu["streams"].items():
        offers = list(line["slots"].values())
        reasons = Counter(q["state"] for q in offers for _ in q["pair"])
        strategy = Counter(
            (q.get("replacement") or {}).get("strategy", "unfilled")
            for q in offers
            if q["state"] != "eligible"
            for _ in q["pair"]
        )
        streams[name] = {
            "all": line["counts"],
            "slots": dict(reasons),
            "refill": dict(strategy),
            "search": line["regeneration"].get("status"),
        }
    starts = {}
    for label, digest in receipt["pools"].items():
        pool = p.load(home / label / "pool.json", digest)
        items = list(pool["costs"].values())
        unique = {v["stamp"]: v for v in items}
        if len(items) != len(menu["arms"][label]) or len(unique) != pool["computed"]:
            raise ValueError("Initial slot accounting")
        starts[label] = {
            "starts": pool["charged"],
            "eligible": pool["eligible"],
            "distinct": pool["computed"],
            "issues": dict(Counter(x for v in items for x in v["issues"])),
            "calls": sum(v["calls"] for v in items),
            "unique_calls": sum(v["calls"] for v in unique.values()),
            "cached": sum(v["from_archive"] for v in unique.values()),
            "unique_successes": sum(not v["issues"] for v in unique.values()),
        }
    physical = [v for v in receipt["recipes"].values() if not v["from_archive"]]
    return {
        "streams": streams,
        "pools": starts,
        "unique_new": len(physical),
        "unique_calls": sum(x["calls"] for x in physical),
        "n_witnesses": len(menu["evidence"]["pairs"]),
    }


def _case(t, home, name, entry, old, kept, cache):
    case = p.load(home / "case.json", entry["decision"])
    if ids.sha(home / "case.json") != entry["raw"]:
        raise ValueError("Changed training choice")
    job = p.load(home / "work/study/complete.json", entry["work"])
    if job["result"] != {k: v for k, v in entry.items() if k != "work"} or any(
        entry[k] != v
        for k, v in upstream.release(home, case, name.split("/")[1]).items()
    ):
        raise ValueError("Job accounting mismatch")
    initial = p.load(home / "initial/receipts.json", case["initial"])
    total = _initial(home / "initial", initial)
    arms = {}
    stages = {}
    for group, link in case["groups"].items():
        place = home / "groups" / group
        chain = p.load(place / "chain.json", link["chain"])
        if not link["policies"]:
            raise ValueError("Empty study group")
        for label in link["policies"]:
            section = chain["stages"]
            arms[label] = _arm(
                t, case, home, label, place / "late", link["local"], cache
            )
            steps = chain["work"] | {
                "initial": total["pools"][label],
                "late": arms[label]["work"] | {"starts": arms[label]["work"]["slots"]},
            }
            charged = sum(v["starts"] for v in steps.values())
            if charged > 73:
                raise ValueError("Policy cap exceeded")
            stages[label] = {
                "starts": charged,
                "calls": sum(v["calls"] for v in steps.values()),
                "steps": steps,
                "route": chain["kind"],
                "invitation": chain["invited"],
                "group": group,
                "reused": chain["original_reused"],
                "losses": {k: v["loss"] for k, v in section.items()},
                "flags": {k: v["diagnostic"]["decision"] for k, v in section.items()},
                "regressions": {
                    k: v["regressions"] for k, v in section.items() if v["regressions"]
                },
            }
    if set(stages) != set(catalogue.ARMS):
        raise ValueError("Missing early policy")
    if old:
        root = old / "jobs" / name
        late = p.load(root / "receipt.json", kept["tasks"][name]["decision"])
        if p.digest(late) != case["prior"]:
            raise ValueError("Wrong antecedent")
    else:
        root = home / "groups" / stages["unchanged"]["group"] / "late"
        late = case["groups"][stages["unchanged"]["group"]]["local"]
    _, cost = trial.summary(root, late)
    for label in local.ARMS:
        arms[label] = _arm(t, case, home, label, root, late, cache)
    plan = p.load(root / "starts.json", late["plan"])["search"]
    ranking = {
        k: plan.get(k)
        for k in ("action", "declined", "selected", "trace_calls", "ports")
    }
    ranking["leaders"] = [
        q for q in plan.get("ranked", []) if q["seed"] in (plan.get("selected") or [])
    ]
    ranking["candidates"] = len(plan.get("ranked", []))
    return {
        "arms": arms,
        "early": stages,
        "initial": total,
        "local": ranking,
        "distinct_local": cost,
        "elapsed": {k: job[k] for k in ("cpu_ns", "wall_ns", "interrupted")},
    }


def run(public, root, pin, dest, *, previous=None, verify=False):
    """All jobs, immutable identity, no schedules, and no dependence on scores."""
    lock = p.load(root / "training/lock.json", pin)
    plan = p.load(root / "plan.json", lock["plan"])
    if (not previous) != (not plan["previous"]) or method.version() != plan["method"]:
        raise ValueError("Changed method or incomplete training history")
    kept = p.load(previous / "lock.json", plan["previous"]) if previous else None
    digest = p.save(
        dest / "registration.json",
        {
            "training": pin,
            "method": lock["method"],
            "code": ids.sha(Path(__file__)),
            "diagnosis": ids.sha(Path(masked.__file__)),
        },
        verify=verify,
    )
    seals = {}
    table = registry.cases(public, lock["manifest"])
    for key in sorted(table, reverse=verify):
        entry = table[key]
        packet, req = registry.public_paths(public, entry)
        identity = registry.packet_identity(public, entry)
        ev = Intervals(inputs.load(packet, req).data)
        cache = {}
        jobs = [name for name in lock["jobs"] if name.split("/")[0] == key]
        for name in sorted(jobs, reverse=verify):
            if plan["assignments"][name]["input"] != identity:
                raise ValueError("Changed public task")
            z = _case(
                ev,
                root / "jobs" / name,
                name,
                lock["jobs"][name],
                previous,
                kept,
                cache,
            )
            seals[name] = p.save(
                dest / "cases" / (name + ".json"),
                {"job": name, "analysis": digest, **z},
                verify=verify,
            )
    if seals.keys() != lock["jobs"].keys():
        raise ValueError("Incomplete diagnostic coverage")
    return p.save(
        dest / "summary.json", {"analysis": digest, "jobs": seals}, verify=verify
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("public", "root", "pin", "dest", "previous"):
        parser.add_argument(
            "--" + k, type=str if k == "pin" else Path, required=k != "previous"
        )
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
