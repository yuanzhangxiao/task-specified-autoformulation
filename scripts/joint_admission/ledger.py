"""Read only sealed training artifacts. Verify matched work and preserved routes."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_completion import offers
from scripts.guarded_completion import diagnostic
from scripts.information_revision import tables, upstream
from scripts.robust_transfer import backup, solver

from . import edits, fit, local, method, policy


def _check(test):
    if not test:
        raise ValueError("Inconsistent work or selection receipt")


def stamp(plan: dict, recipe: dict, loss: str):
    """Reconstruct the cache address from the independently serialized start."""
    seed = recipe["offer"]["seed"]
    return p.digest(
        {
            "method": plan["method"],
            "data": plan["design"],
            "loss": loss,
            "seed": ids.content_hash([seed["model"], seed["theta"], seed["addition"]]),
            "blocks": recipe["blocks"],
            "thresholds": plan["limits"] if loss == "joint" else None,
        }
    )


def _check_run(root, key, z, known):
    if key not in known:
        run = p.load(root / "attempts" / (key + ".json"), z["receipt"])
        elapsed = p.load(root / "attempts/times" / (key + ".json"))
        w = run["work"]
        _check(
            run["plan"] == key
            and run["objective"] == z["objective"]
            and elapsed["fit"] == z["receipt"]
            and elapsed["seconds"] >= 0
            and 0 <= w["calls"] <= w["cap"] == 108
            and 0 <= w["audits"] == len(run["audits"]) <= 2
        )
        known[key] = (z["receipt"], run, elapsed["seconds"])
    seal, run, _ = known[key]
    _check(z["receipt"] == seal and z["status"] == run["status"])
    rows = z["endpoints"]
    w = run["work"]
    efforts = {
        "slots": 1,
        "calls": w["calls"],
        "unstable": w["unstable"],
        "audits": len(rows),
        "refinements": sum(q["refinements"] for q in rows),
        "reviews": sum("review" in q for q in rows),
        "ablations": sum("removal" in q for q in rows),
    }
    _check(z["work"] == efforts and len(rows) == w["audits"])
    for j, (q, raw) in enumerate(zip(rows, run["audits"], strict=True)):
        _check(
            q["result"]["theta"] == raw["theta"]
            and q["slot"] == f"{z['slot']}.{j}"
            and q["source"] == z["source"]
        )
    return efforts


def _endpoint(q, chosen):
    passed = not q["rejected"] and q.get("admissible", True)
    verified = q.get("boundary", {}).get("verified", False)
    _check((not passed or verified) and (not chosen or passed))
    r = q["result"]
    return {
        "point": q["slot"],
        "local_choice": chosen,
        "loss": r.get("loss"),
        "worst": max(r.get("per_event", []), default=None),
        "targets": r.get("per_target"),
        "shape": q.get("shape", {}).get("mse"),
        "rejected": q["rejected"],
        "certificate": verified,
        "accepted": passed,
        "veto": q.get("reasons", []),
        "deletion": q.get("removal", {}).get("loss_change"),
        "factor": r.get("factor", 1),
    }


def _scope(root, home, code, job, scope, meta, rows, known):
    folder = home / scope
    result = p.load(folder / "results.json", meta["result"])
    plan = p.load(folder / "plan.json", result["plan"])
    where = {"job": job, "scope": scope}
    _check(plan["method"] == code and meta["work"] == result["work"])
    if "forecasts" in meta:
        f = p.load(folder / "omitted.json", meta["forecasts"])
        _check(
            f["result"] == meta["result"]
            and f["forecasts"].keys() == meta["scores"].keys()
        )
    proposals = plan.get("proposals", {})
    prefix = {
        "screen": plan.get("screen", {}),
        "reused_starts": len(plan["warm_starts"]),
        "previous_vetoes": sum(x["vetoed"] for x in plan["warm_starts"]),
    }
    rows["screens"].append(
        where | prefix | {"counts": {k: len(v) for k, v in proposals.items()}}
    )
    tally = Counter()
    selected = {}
    addressed = set()
    for kind, items in proposals.items():
        _check(len(items) <= edits.LIMITS[kind])
        for i, choice in enumerate(items):
            for loss in fit.LOSSES:
                k = local.label(loss, kind)
                slot = k + "-" + str(i)
                addressed.add(slot)
                z = p.load(folder / "slots" / (slot + ".json"), result["slots"][slot])
                key = stamp(plan, choice, loss)
                _check(
                    z["plan"] == result["plan"]
                    and z["slot"] == slot
                    and z["stamp"] == key
                    and z["objective"] == loss
                    and z["source"] == kind
                )
                effort = _check_run(root, key, z, known)
                tally.update(effort)
                detail = where | {
                    "slot": slot,
                    "objective": loss,
                    "family": kind,
                    "start": choice["origin"],
                    "key": key,
                }
                rows["fits"].append(detail | effort | {"status": z["status"]})
                for q in z["endpoints"]:
                    _check(q["model"] == choice["offer"]["seed"]["model"])
                    picked = result["choices"][k] == q["slot"]
                    if picked:
                        selected[k] = q
                    rows["checks"].append(detail | _endpoint(q, picked))
    _check(addressed == set(result["slots"]) and tally == Counter(result["work"]))
    _check(
        {k: q["slot"] for k, q in selected.items()}
        == {
            k: v
            for k, v in result.get("choices", {}).items()
            if k != offers.CONTROL and v
        }
    )
    return selected


def _decision(job, arm, service, prior, point, info):
    v = service["selected"]
    before = prior["selected"]
    changed = bool(info["winners"][arm])
    _check((service != prior) == changed)
    changes = {}
    if changed:
        _check(
            v == point
            and point["boundary"]["verified"]
            and point["admissible"]
            and backup.protects(before, point)
            and (service["supported"] or not prior["supported"])
        )
        changes = diagnostic.losses(before["result"], v["result"])
        _check(not any(q["violation"] for q in changes.values()))
    return {
        "job": job,
        "arm": arm,
        "status": info["action"],
        "changed": changed,
        "winner": info["winners"][arm],
        "supported": service["supported"],
        "approved_sign": True if changed else info["certificate"]["verified"],
        "before_sign": info["certificate"]["reason"],
        "before": prior["primary"],
        "after": service["primary"],
        "numerical_identity": backup.identity(v) if v else None,
        "sizes": list(solver.size(v)) if v else [],
        "loss": v["result"]["loss"] if v else None,
        "worst": max(v["result"]["per_event"])
        if v and "per_event" in v["result"]
        else None,
        "changes": changes,
    }


def extract(root: Path, pin: str):
    lock = p.load(root / "training/lock.json", pin)
    code = lock["method"]
    plan = p.load(root / "plan.json", lock["plan"])
    _check(
        code == p.digest(method.version()) == p.digest(plan["method"])
        and set(lock["jobs"]) == set(plan["assignments"])
    )
    rows = defaultdict(list)
    known = {}
    for job, meta in sorted(lock["jobs"].items()):
        home = root / "jobs" / job
        case = p.load(home / "case.json", meta["decision"])
        _check(p.sha(home / "case.json") == meta["raw"])
        start = p.load(home / "start.json", case["registration"])
        effort = p.load(home / "work/study/complete.json", meta["work"])
        _check(
            start["assignment"] == job
            and start["plan"] == lock["plan"]
            and start["prior"] == plan["assignments"][job]["older"]
            and effort["result"]["decision"] == meta["decision"]
        )
        rows["runtime"].append(
            {"job": job, **{k: effort[k] for k in ("interrupted", "cpu_ns", "wall_ns")}}
        )
        info = case["completion"]
        selected = {}
        work = Counter()
        if "full" in info:
            for j, scope in enumerate([*info["folds"], info["full"]]):
                selected = _scope(
                    root,
                    home,
                    code,
                    job,
                    f"fold-{j}" if j < 3 else "full",
                    scope,
                    rows,
                    known,
                )
                work.update(scope["work"])
            cv, comparison = policy.eligible(info["folds"])
            _check(info["comparison"] == comparison and info["eligible"] == cv)
            for label, z in comparison.items():
                if label != "reason":
                    rows["groups"].append(
                        {
                            "job": job,
                            "procedure": label,
                            **z,
                            "eligible": label in cv,
                            "full": label in selected,
                        }
                    )
        _check(work == Counter(info["work"]) and info["method"] == code)
        prior = upstream.model(home, case, policy.PRIOR)
        _check(p.digest(prior) == info["incumbent"])
        for arm in policy.ARMS:
            point = None
            if winner := info["winners"][arm]:
                key = local.label("joint" if arm == "fixed" else arm, winner["family"])
                point = selected[key]
                _check(
                    key in info["eligible"]
                    and point["slot"] == winner["slot"]
                    and (arm != "fixed" or winner["family"] == "fixed")
                )
            service = upstream.model(home, case, arm)
            rows["decisions"].append(_decision(job, arm, service, prior, point, info))
    _check(set(known) == {z.stem for z in (root / "attempts").glob("*.json")})
    tally = Counter()
    for name, (_, run, seconds) in sorted(known.items()):
        q = run["work"]
        rows["distinct"].append(
            {
                "key": name,
                "objective": run["objective"],
                "seconds": seconds,
                "calls": q["calls"],
                "audits": q["audits"],
                "unstable": q["unstable"],
            }
        )
        tally.update({k: q[k] for k in ("calls", "audits", "unstable")})
    return rows, {
        "assignments": len(lock["jobs"]),
        "changed": dict(Counter(v["arm"] for v in rows["decisions"] if v["changed"])),
        "logical": {
            k: sum(v[k] for v in rows["fits"])
            for k in (
                "slots",
                "calls",
                "unstable",
                "audits",
                "reviews",
                "ablations",
                "refinements",
            )
        },
        "physical": {
            "slots": len(known),
            **dict(tally),
            "fit_seconds": fsum(v["seconds"] for v in rows["distinct"]),
        },
        "cpu_seconds": fsum(v["cpu_ns"] for v in rows["runtime"]) * 1e-9,
    }


def run(root: Path, pin: str, dest: Path, *, verify=False):
    rows, totals = extract(root, pin)
    files = {
        k: tables._csv(dest / (k + ".csv"), v, verify) for k, v in rows.items() if v
    }
    result = {
        "training": pin,
        "source": p.sha(Path(__file__)),
        "files": files,
        "totals": totals,
    }
    return {"pin": p.save(dest / "index.json", result, verify=verify), "totals": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("root", "pin", "dest"):
        parser.add_argument(
            "--" + name, required=True, type=str if name == "pin" else Path
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
