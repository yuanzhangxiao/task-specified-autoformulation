"""Read-only training audit of qualified and rejected constrained endpoints.

Do not submit, forecast on a new batch or modify any estimator. Earlier
constant-input counterexamples may be used solely as algebraic stress checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths.integrate import inputs
from scripts.graph_completion import search, validate
from scripts.information_revision import tables, upstream
from scripts.model_discovery import inputs as public_data
from scripts.robust_transfer import backup, models
from scripts.scratch_transfer import registry
from scripts.verification_feedback import decisions

from . import certificate, method, policy


def costs(result):
    return {
        "mean": result["loss"],
        "targets": result["per_target"],
        "worst": max(result["per_event"]),
    }


def losses(old, new):
    a, b = costs(old), costs(new)
    pairs = [("mean", a["mean"], b["mean"]), ("worst", a["worst"], b["worst"])]
    pairs.extend(
        (f"target_{i + 1}", r, s)
        for i, (r, s) in enumerate(zip(a["targets"], b["targets"], strict=True))
    )
    return {
        k: {
            "before": x,
            "after": y,
            "ceiling": decisions.ceiling(x),
            "violation": y > decisions.ceiling(x),
        }
        for k, x, y in pairs
    }


def _recheck(t, source, q):
    """Re-run a previous *unscored* domain witness from the exact same starts."""
    equations = validate.system(t.brief.keys, q)
    units = validate.units(t.rows)
    initial = inputs(t.rows[0])
    time = initial["time"]
    twice = time + [x + time[-1] - time[0] for x in time[1:]]
    observed_starts = [inputs(r)["initial"] for r in t.rows]
    rows = []
    for obj in source["checks"]:
        target = t.brief.keys[obj["target"]]
        if obj["duration"] != twice[-1] - twice[0]:
            raise ValueError("Different time coordinates")
        signals = obj["physical_inputs"]
        block = {
            k: {n: [signals[n]] * len(twice) for n in initial[k]}
            for k in ("inputs", "auxiliaries")
        }
        for v in obj["starts"]:
            if v["start"] not in observed_starts:
                raise ValueError("Foreign start")
            design = initial | block | {"time": twice, "initial": v["start"]}
            y = validate.replay(equations, units, design)[target]
            rows.append(
                {
                    "question": p.digest(design),
                    "target": target,
                    "previous_minimum": v["minimum"],
                    "counterfactual_minimum": float(min(y)),
                }
            )
    return rows


def _measure(t, point):
    """Verify the proof at exactly the output vector that was audited."""
    proof = certificate.assess(t, point)
    if "boundary" in point and proof != point["boundary"]:
        raise ValueError("Stored proof does not match")
    return {
        "proof": proof,
        "model": backup.identity(point),
        "description": models.equations(t.brief, point),
        "rates": point["model"],
        "parameters": point["result"]["theta"],
        "performance": costs(point["result"]),
    }


def _inspect(home, certified, root, t, meta, job, catalog):
    staged = meta["completion"]
    prior = upstream.model(home, meta, policy.PRIOR)["selected"]
    accepted = []
    slots = []
    activity = []
    for label, part in [
        *((f"fold-{j}", v) for j, v in enumerate(staged["folds"])),
        ("full", staged["full"]),
    ]:
        f = home / label
        rec = p.load(f / "results.json", part["result"])
        if rec["receipts"] != part["receipts"]:
            raise ValueError("Detached finalist audit")
        activity.append(rec["work"])
        for key, pin in rec["receipts"].items():
            info = p.load(f / (key + ".json"), pin)
            w = info.get("work", {})
            stamp = info.get("stamp")
            if stamp:
                run = p.load(root / "attempts" / (stamp + ".json"), info["fit"])
                if run["work"] != w or run["plan"] != stamp:
                    raise ValueError("Changed numerical effort")
                catalog[stamp] = w
            slots.append(
                {
                    "job": job,
                    "scope": label,
                    "recipe": key,
                    "status": info["status"],
                    "reason": info.get("reason"),
                    "key": stamp,
                    "calls": w.get("calls", 0),
                    "audits": w.get("audits", 0),
                    "decision": info["choice"],
                }
            )
            if label != "full":
                continue
            for q in info["endpoints"]:
                proof = certificate.assess(t, q)
                if q.get("boundary", proof) != proof:
                    raise ValueError("Unreproducible proof")
                if not q["rejected"] and proof["verified"]:
                    accepted.append(q)
                certified.append(
                    {
                        "job": job,
                        "recipe": key,
                        "status": info["status"],
                        "slot": q["slot"],
                        "loss": q["result"].get("loss"),
                        "certified": proof["verified"],
                        "finite_horizons": proof["finite_horizons"],
                        "removed_indices": info.get("zeroed", []),
                        "admissible": q.get("admissible", False),
                        "group_pass": key in staged["eligible"],
                        "failures": q.get("reasons", q["rejected"]),
                    }
                )
    if search.totals(activity) != staged["work"]:
        raise ValueError("Incorrect search budget")
    best = min(accepted, key=lambda q: q["result"]["loss"], default=None)
    return slots, prior, best


def run(
    root: Path,
    public: Path,
    pin: str,
    dest: Path,
    *,
    witnesses: Path,
    witness_pin: str,
    verify=False,
):
    lock = p.load(root / "training/lock.json", pin)
    examples = p.load(witnesses / "index.json", witness_pin)
    previous = p.load(witnesses / "plan.json", examples["plan"])
    plan = p.load(root / "plan.json", lock["plan"])
    if (
        lock["method"] != p.digest(method.version())
        or previous["training"] != plan["training"]
    ):
        raise ValueError("Foreign source")
    spec = p.save(
        dest / "plan.json",
        {
            "input": pin,
            "witness_index": witness_pin,
            "code": p.sha(Path(__file__)),
            "check": p.sha(Path(validate.__file__)),
        },
        verify=verify,
    )
    roster = registry.cases(public, lock["manifest"])
    jobs = []
    endpoints = []
    slots = []
    effort = []
    active = {}
    catalog = {}
    cache = {}
    for job, receipt in sorted(lock["jobs"].items()):
        folder = root / "jobs" / job
        case = p.load(folder / "case.json", receipt["decision"])
        record = case["completion"]
        if (
            not record["new_certificate"]
            and case["models"][policy.PRIMARY] != case["models"][policy.PRIOR]
        ):
            raise ValueError("Unreported replacement")
        effort.append(record["work"])
        row = {
            "job": job,
            "status": record["action"],
            "changed": record["new_certificate"],
            "winner": record.get("selected"),
            **record["work"],
        }
        jobs.append(row)
        if not record.get("full"):
            continue
        problem = public_data.load(
            *registry.public_paths(public, roster[job.split("/")[0]])
        )
        t = problem.data
        if problem.identity != case["inputs"]:
            raise ValueError("Unverified training data")
        log, old, best = _inspect(folder, endpoints, root, t, case, job, catalog)
        slots.extend(log)
        report = {
            "plan": spec,
            "job": job,
            "previous": _measure(t, old),
            "opportunity": None,
        }
        if best:
            report["opportunity"] = _measure(t, best) | {
                "admitted": best["admissible"],
                "reasons": best["reasons"],
                "recipe": best["source"],
                "losses": losses(old["result"], best["result"]),
            }
            if job in examples["jobs"]:
                source = p.load(
                    witnesses / job / "boundaries.json", examples["jobs"][job]
                )
                if source["job"] != job or source["input"] != p.digest(
                    [upstream.model(folder, case, policy.PRIOR), problem.identity]
                ):
                    raise ValueError("Witness for different equation")
                stamp = p.digest(
                    [source["checks"], problem.identity, backup.identity(best)]
                )
                if stamp not in cache:
                    cache[stamp] = _recheck(t, source, best)
                report["witnesses"] = cache[stamp]
        active[job] = p.save(dest / "jobs" / job / "review.json", report, verify=verify)
    files = {
        k: tables._csv(dest / (k + ".csv"), rows, verify)
        for k, rows in (
            ("assignments", jobs),
            ("slots", slots),
            ("endpoints", endpoints),
        )
        if rows
    }
    summary = {
        "plan": spec,
        "files": files,
        "jobs": active,
        "status": dict(Counter(r["status"] for r in jobs)),
        "effort": search.totals(effort),
        "unique": {
            "fits": len(catalog),
            "calls": sum(w["calls"] for w in catalog.values()),
            "audits": sum(w["audits"] for w in catalog.values()),
        },
    }
    return {"pin": p.save(dest / "index.json", summary, verify=verify), **summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("root", "public", "pin", "dest", "witnesses", "witness-pin"):
        parser.add_argument(
            "--" + k, type=str if k in ("pin", "witness-pin") else Path, required=True
        )
    parser.add_argument("--verify", action="store_true")
    print(p.encode(run(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
