"""Training-only examples behind every repair rate. No vote in model selection."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.flow_verifier import public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction.training import Sources
from scripts.process_evidence import review as replay

from . import choices, diagnosis, experiment, forecast, guard, ledger, panels


def diff(parent: dict, child: dict) -> dict:
    """Process edits in the stated coordinates, before combining equal terms."""
    if any("model" not in x for x in (parent, child)):
        return {"changed_representation": True}

    def features(x):
        m = x["model"]
        rows = Counter(
            (
                tuple(sorted(f["effects"])),
                tuple(sorted(f["factors"])),
                f["shape"],
                f["free"],
            )
            for f in m["flows"]
        )
        return m["hidden"], rows

    left, p = features(parent)
    right, q = features(child)
    return {
        "changed_representation": False,
        "kept": sum((p & q).values()),
        "removed": sorted((p - q).elements()),
        "added": sorted((q - p).elements()),
        "previous_hidden": left,
        "new_hidden": right,
    }


def best(records: dict):
    """Choose an illustration without mistaking lower loss for verified support."""
    eligible = choices.protected(records)
    for condition, qualifier in (
        ("supported", lambda v: v["grade"] == "supported"),
        ("protected_only", lambda v: True),
    ):
        key = diagnosis.cheapest({k: v for k, v in eligible.items() if qualifier(v)})
        if key:
            return condition, key
    return "none", None


def pack(t, initial, assessment):
    code, data = replay.anonymous(t.brief, t.data.info, initial)
    return {
        "id": code,
        "fit": data,
        "loss": initial["result"]["loss"],
        "grade": assessment["grade"],
        "checks": assessment["checks"],
        "optional": assessment["optional"],
    }


def illustration(t, p, name, records, capacity):
    result, slot = best(records)
    if (slot if result == "supported" else None) != capacity["best_slot"]:
        raise ValueError("Different best supported child")
    if slot is None:
        return {"result": result, "slot": slot}
    rec = records[slot]
    child = public.fitted(rec)
    details = pack(t, child, rec["assessment"])
    q = rec["option"]
    parent = q["parent"]
    prior = None
    if parent != "root":
        mid = records[parent]
        prior = pack(t, public.fitted(mid), mid["assessment"]) | {
            "slot": parent,
            "source": mid["option"]["source"],
            "operator": mid["option"]["family"],
        }
    if result == "supported" and capacity["best_loss"] != details["loss"]:
        raise ValueError("Different loss")
    return details | {
        "result": result,
        "slot": slot,
        "prior": prior,
        "source": q["source"],
        "operator": q["family"],
        "cost": q["cost"],
        "change": diff(p["fits"][name]["option"], child["option"]),
    }


def study(root: Path, lock: str, account: str, reverse=False):
    """Include every attempted intervention, including failures."""
    tables = ledger.load(root, lock, account)
    book, _ = forecast.assigned(root, lock)
    index, parents, jobs = experiment.read(root, book["selection"])
    plus = guard.load(root, index, book["selection"], book["supplement"])
    cases = {}
    cust = {
        (v["packet"], v["panel"], v["parent"], v["method"]): v
        for v in tables["capacity"]
    }
    sources = Sources.at(root.parent, root)
    _, briefs, _ = sources.original.load()
    for k in sorted(parents, reverse=reverse):
        if not any(info["action"] == "construct" for info in jobs[k].values()):
            continue
        p = panels.read(root / "enroll", k, parents[k])
        t, _ = panels.intake(root.parent, p)
        if t.brief.keys != briefs[p["code"]].keys:
            raise ValueError("Wrong coordinates")
        for name, info in sorted(jobs[k].items(), reverse=reverse):
            if info["action"] != "construct":
                continue
            snapshot = pack(t, p["fits"][name], p["rows"][name])
            samples = {}
            for arm in ledger.ARMS:
                v = cust.pop((p["token"], p["panel"], name, arm))
                records, _ = choices.trials(root, index, p, name, arm, plus)
                samples[arm] = illustration(t, p, name, records, v)
            cases[k + "/" + name] = {
                "system": book["tasks"][p["code"] + "/full"]["system"],
                "panel": p["panel"],
                "parent": name,
                "roles": info["roles"],
                "before": snapshot,
                "after": samples,
            }
    if cust:
        raise ValueError("Missing construction attempt")
    return ids.write(
        root / "account" / "cases.json",
        locks.plain(
            {
                "source": ids.sha(Path(__file__)),
                "lock": lock,
                "tables": account,
                "cases": cases,
            }
        ),
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("lock")
    cli.add_argument("account")
    cli.add_argument("--reverse", action="store_true")
    a = cli.parse_args()
    with _lock(a.root / "account"):
        print(study(a.root, a.lock, a.account, a.reverse))
