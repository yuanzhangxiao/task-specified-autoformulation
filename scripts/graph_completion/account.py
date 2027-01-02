"""Reconstruct the full training decision and effort ledger after locking."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.information_revision import tables, upstream
from scripts.robust_transfer import backup, solver

from . import method, search, selector


def _scope(
    root: Path,
    digest: str,
    prefix: dict,
    folder: Path,
    receipt: dict,
    rows,
    fits,
    selected,
):
    data = p.load(folder / "results.json", receipt["result"])
    plan = p.load(folder / "plan.json", data["plan"])
    if (
        plan["method"] != digest
        or receipt["work"] != data["work"]
        or data["comparable"] != receipt["comparable"]
    ):
        raise ValueError("Changed scope")
    p.load(folder / "menu.json", data["offers"])
    if "forecasts" in receipt:
        f = p.load(folder / "omitted.json", receipt["forecasts"])
        if f["fit"] != receipt["result"]:
            raise ValueError("Wrong selection for omitted inputs")
    tally = Counter()
    for slot, seal in data["slots"].items():
        z = p.load(folder / "slots" / (slot + ".json"), seal)
        if z["slot"] != slot or z["plan"] != data["plan"]:
            raise ValueError("Rebound slot")
        k = z["stamp"]
        if k not in fits:
            f = p.load(root / "attempts" / (k + ".json"), z["receipt"])
            time = p.load(root / "attempts/times" / (k + ".json"))
            if f["plan"] != k or time["fit"] != z["receipt"] or time["seconds"] < 0:
                raise ValueError("Unbound fit or effort")
            fits[k] = {
                "id": z["receipt"],
                "work": f["work"],
                "seconds": time["seconds"],
                "parameters": f["parameters"],
                "expanded": f["expanded"],
                "progress": f["progress"],
            }
        fit = fits[k]
        w = z["work"]
        ends = z["endpoints"]
        if (
            z["receipt"] != fit["id"]
            or w != fit["work"]
            or not 0 <= w["calls"] <= w["cap"] <= 108
            or not 0 <= w["audits"] == len(ends) <= 2
        ):
            raise ValueError("Unaccounted fit")
        tally.update(
            {
                "slots": 1,
                "calls": w["calls"],
                "unstable": w["unstable"],
                "audits": len(ends),
                "refinements": sum(c["refinements"] for c in ends),
                "reviews": sum("review" in c for c in ends),
                "ablations": sum("removal" in c for c in ends),
            }
        )
        kind = z["offer"]["kind"]
        rows["starts"].append(
            {
                **prefix,
                "slot": slot,
                "recipe": kind,
                "cache_key": k,
                "parameters": fit["parameters"],
                "expanded": fit["expanded"],
                "termination": w["termination"],
                "audits": w["audits"],
                "unstable": w["unstable"],
                "calls": w["calls"],
                "advancing": fit["progress"]["recent_material_progress"],
                "qualified": sum(q.get("admissible", False) for q in ends),
            }
        )
        for c in ends:
            chosen = data["choices"][kind] == c["slot"]
            if chosen:
                selected[kind] = c
            rows["endpoints"].append(
                {
                    **prefix,
                    "recipe": kind,
                    "slot": c["slot"],
                    "finalist": chosen,
                    "loss": c["result"].get("loss"),
                    "rejected": c["rejected"],
                    "mesh_refinements": c["refinements"],
                    "decision": c.get("admissible"),
                    "reasons": c.get("reasons", []),
                    "deletion": c.get("removal", {}).get("status"),
                    "loss_on_deletion": c.get("removal", {}).get("loss_change"),
                }
            )
    if tally != Counter(data["work"]) or {
        k: v["slot"] for k, v in selected.items()
    } != {k: v for k, v in data["choices"].items() if v}:
        raise ValueError("Effort or nominee mismatch")
    return plan


def _active(root, home, digest, name, c, rows, fits):
    reg = p.load(home / "splits.json", c["registration"])
    if reg["method"] != digest or len(reg["splits"]) != len(c["folds"]):
        raise ValueError("Unknown fold allocation")
    for j, (split, fold) in enumerate(zip(reg["splits"], c["folds"], strict=True)):
        if "result" not in fold:
            continue
        _scope(
            root,
            digest,
            {"job": name, "scope": f"fold-{j}"},
            home / f"fold-{j}",
            fold,
            rows,
            fits,
            {},
        )
        for k, stat in fold["scores"].items():
            if [u["index"] for u in stat["events"]] != split["omit"]:
                raise ValueError("Held event mismatch")
            for event in stat["events"]:
                rows["internal"].append(
                    {
                        "job": name,
                        "fold": j,
                        "procedure": k,
                        "available": fold["comparable"],
                        "eligible": k in c["eligible"],
                        "mean": stat["mean"],
                        **event,
                    }
                )
    eligible, detail = selector.predictive(c["folds"])
    expected = search.totals(
        [v["work"] for v in [*c["folds"], c["full"]] if "work" in v]
    )
    if eligible != c["eligible"] or detail != c["comparison"] or expected != c["work"]:
        raise ValueError("Different predictive comparison")
    selected = {}
    plan = _scope(
        root,
        digest,
        {"job": name, "scope": "full"},
        home / "full",
        c["full"],
        rows,
        fits,
        selected,
    )
    return selected, plan["baseline"]


def extract(root: Path, pin: str):
    """Audit all decisions including inactive cases, and charge distinct refits once."""
    data = p.load(root / "training/lock.json", pin)
    plan = p.load(root / "plan.json", data["plan"])
    if (
        data["method"] != p.digest(method.version())
        or plan["method"] != method.version()
    ):
        raise ValueError("Training code changed")
    rows = defaultdict(list)
    votes = Counter()
    fits = {}
    times = []
    effort = []
    for name, job in data["jobs"].items():
        home = root / "jobs" / name
        case = p.load(home / "case.json", job["decision"])
        timer = p.load(home / "work/study/complete.json", job["work"])
        if (
            timer["result"] != {k: v for k, v in job.items() if k != "work"}
            or timer["reservation"] != job["entry"]
        ):
            raise ValueError("Inconsistent effort record")
        times.append(timer)
        source = upstream.model(home, case, selector.BASE)
        parent = source["selected"]
        c = case["completion"]
        if c["incumbent"] != p.digest(source):
            raise ValueError("Changed parent")
        votes[c["action"]] += 1
        effort.append(c["work"])
        active = c["action"] == "complete"
        finalists, old = (
            _active(root, home, data["method"], name, c, rows, fits)
            if active
            else ({}, None)
        )
        for arm in selector.ARMS:
            route = upstream.model(home, case, arm)
            changed = route != source
            point = route["selected"]
            if changed:
                nomination = c["winners"][arm]
                if (
                    not active
                    or point != finalists[nomination["method"]]
                    or nomination["slot"] != point["slot"]
                    or not point["admissible"]
                    or (arm == "crossfit" and point["source"] not in c["eligible"])
                ):
                    raise ValueError("Unexplained change")
            elif c["winners"][arm]:
                raise ValueError("Identical winner logged as a change")
            w = point["response"] if changed else old
            loc = {"job": name, "arm": arm}
            result = (point or {}).get("result", {})
            if w:
                for q in w["gaps"]:
                    rows["blocked"].append(loc | q)
                for q in w["whole"]["pairs"]:
                    rows["contrasts"].append(loc | q)
            orig = (parent or {}).get("result", {})
            if result and orig:
                for j, (a, b) in enumerate(
                    zip(orig["per_event"], result["per_event"], strict=True)
                ):
                    rows["events"].append(
                        loc | {"index": j, "before": a, "after": b, "change": b - a}
                    )
            rows["assignments"].append(
                {
                    **loc,
                    "action": c["action"],
                    "floor": (c["diagnosis"] or {}).get("floor"),
                    "changed": changed,
                    "method": point["source"] if changed else "existing",
                    "equation": backup.identity(point) if point else None,
                    "supported": route["supported"],
                    "loss": result.get("loss"),
                    "targets": result.get("per_target"),
                    "worst": max(result.get("per_event", []), default=None),
                    "size": list(solver.size(point)) if point else None,
                    "visibility": w["whole"]["visible"] if w else None,
                    "contrast_mse": w["whole"]["mean_sq_error"] if w else None,
                    "blocked_mse": w["focus_mse"] if w else None,
                    "directions": sum(t["direction"] for t in w["gaps"]) if w else None,
                    "blocked": len(w["gaps"]) if w else None,
                    "removed_loss_delta": point["removal"]["loss_change"]
                    if changed
                    else None,
                }
            )
    actual = {f.stem for f in (root / "attempts").glob("*.json")}
    if set(fits) != actual:
        raise ValueError("Unrecorded physical attempt")
    totals = {
        "actions": dict(votes),
        "logical": search.totals(effort),
        "physical": {
            "distinct": len(fits),
            **{
                k: sum(f["work"][k] for f in fits.values())
                for k in ("calls", "audits", "unstable")
            },
            "seconds": fsum(f["seconds"] for f in fits.values()),
        },
        "cpu_s": sum(u["cpu_ns"] for u in times) / 1e9,
        "job_wall_s": sum(u["wall_ns"] for u in times) / 1e9,
        "resumed": sum(u["interrupted"] for u in times),
    }
    return dict(rows), totals


def run(root, pin, dest, *, verify=False):
    rows, totals = extract(root, pin)
    stats = {
        k: tables._csv(dest / (k + ".csv"), v, verify) for k, v in rows.items() if v
    }
    receipt = p.save(
        dest / "index.json",
        {
            "training": pin,
            "files": stats,
            "cost": totals,
            "script": p.sha(Path(__file__)),
        },
        verify=verify,
    )
    return {"pin": receipt, "cost": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for arg in ("root", "pin", "dest"):
        parser.add_argument(
            "--" + arg, type=str if arg == "pin" else Path, required=True
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
