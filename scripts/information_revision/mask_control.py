"""Exploratory interval gate on the already registered local ranking.

The census has no optimizer. The second command can fit only replacement
rows of this exact census. It has no mechanism for issuing predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import geometry
from scripts.graph_release import locks
from scripts.integration_audit.training import edges
from scripts.robust_transfer import backup, menu, models, solver
from scripts.robust_transfer.surgery import Seed

from . import archive, checks, edits, local, masked, ports, ranking, trial
from .intervals import Intervals

PIN = "cf0960f28564cbad566db039c01208584e056eeae0b086603bd64ad625307584"
BASE = "8dbbb556e225be2ea923bab6558e9b292e4e98c5a1163607912bd9935a45cca8"
PRECISIONS = ("joint", "joint_fine")


def _materialize(b, ev, plan):
    """The earlier table fixes each candidate, its order and exact numerical start."""
    ranking_rows = plan["ranked"]
    seed = Seed.parent(b.point)
    f = models.build(ev.t.brief, seed.model, seed.addition)
    trace = geometry.trace(f, ev.t.data, np.asarray(seed.theta))
    speeds = edits.rates(ev.t.data)
    vectors = {}
    for row in ranking_rows:
        requested = ports.Port(**row["port"])
        drop = tuple(row["removal"])
        for v in edits.generate(requested, f.model, trace.coords, speeds):
            if (v.mode, v.rate, v.timing) != (row["mode"], row["rate"], row["timing"]):
                continue
            child = edits.graph_for(f.model, v, drop)
            if child.key != row["graph"]:
                continue
            q = edits.transport(ev.t, seed, v, drop)
            if q.identity() == row["seed"]:
                vectors[q.identity()] = locks.plain(asdict(q))
                break
    if (
        len(vectors) != len(ranking_rows)
        or [vectors[k] for k in plan["selected"]] != plan["seeds"]
    ):
        raise ValueError("Unable to reproduce the published start menu")
    return vectors


def blocked(ev, pairs, vector):
    link = vector["link"]
    requested = {
        w.address(): w.stop
        for w in pairs
        if w.target == link["target"] and link["source"] in w.sources
    }
    if not requested:
        raise ValueError("No targeted witness")
    problem = masked.study(ev, vector)
    missed = []
    for v in problem["pairs"]:
        key = v["target"], v["left"], v["right"]
        if key in requested and v["first"] < requested[key]:
            missed.append([*key, v["first"]])
    return missed


def allocate(plan, rejected, offset):
    """Keep the surviving coordinates in place, including their slot objectives."""
    if offset not in (0, 1) or not 0 < len(plan["selected"]) <= 3 - offset:
        raise ValueError("Invalid budget")
    choices = {k["seed"]: k for k in plan["ranked"]}
    if choices.keys() != rejected.keys() or not set(plan["selected"]) <= choices.keys():
        raise ValueError("Incomplete census")
    missing, kept = [], {}
    for i, k in enumerate(plan["selected"], start=offset):
        if rejected[k]:
            missing.append(str(i))
        else:
            kept[str(i)] = k
    used = {choices[k]["graph"] for k in kept.values()}
    legal = [
        v for v in plan["ranked"] if not rejected[v["seed"]] and v["graph"] not in used
    ]
    fill = ranking._diversify(legal, len(missing))
    return {
        "removed": missing,
        "survivors": kept,
        "eligible": len(legal),
        "refill": {i: v["seed"] for i, v in zip(missing, fill, strict=False)},
    }


def _summary(parent, ev, point, work):
    if menu.supported(parent.problem, parent.point) and not menu.supported(
        parent.problem, point
    ):
        raise ArithmeticError("Lost supported reading")
    review = checks.collect(ev, point, before=parent.point)
    return {
        "primary": backup.name(point),
        "loss": point["result"]["loss"],
        "slot": point["slot"],
        "factor": point["result"].get("factor", 1),
        "requested": review.get("focus"),
        "decision": review["decision"],
        "supported": menu.supported(parent.problem, point),
        "proof": masked.study(ev, point),
        "losses": checks.preservation(ev, parent.point, point),
        "work": local.totals(work),
    }


def _choose(ctx, old, slots, keep, additional):
    """Arbitrate by the same eligibility and simplicity rules including the parent."""
    a, b, ev = ctx

    def select(include):
        options = []
        used = []
        for i, item in enumerate(slots):
            if item["original"]:
                if i:
                    raise ValueError("Unrecognized direct position")
                used.append(item)
                options.append(local.raw_slots(a.final["panel"])[0])
            elif str(i) in include:
                chosen = include[str(i)]
                if chosen["slot"] != i or (chosen.get("original") is not False):
                    raise ValueError("Altered slot")
                options.extend(chosen["checkpoints"])
                used.append(chosen)
        return solver.choose(b.point, options), used

    full = {str(i): v for i, v in enumerate(slots) if not v["original"]}
    if select(full)[0] != old["selected"]:
        raise ArithmeticError("Incumbent replay mismatch")
    retained = {k: full[k] for k in keep}
    if any(Seed(**v["seed"]).identity() != keep[k] for k, v in retained.items()) or set(
        retained
    ) & set(additional):
        raise ValueError("Unexpected surviving vector")
    point, used = select(retained | additional)
    if len(used) > 3 or any(
        v["work"]["calls"] > 108 or v["work"]["audits"] > 2 for v in used
    ):
        raise ValueError("Excess work")
    return _summary(b, ev, point, used)


def _bound(s, source, lock):
    home = source / "jobs" / s.name
    tag = lock["tasks"][s.name]["decision"]
    rec = p.load(home / "receipt.json", tag)
    if (
        rec["pins"] != p.digest(s.pins)
        or rec["input"] != s.identity
        or rec["job"] != s.name
    ):
        raise ValueError("Changed assignment")
    trial.summary(home, rec)
    plan = p.load(home / "starts.json", rec["plan"])
    return home, rec, plan


def _context(s, rec, plan):
    a = archive.current(s)
    b = a.before
    if a.seals != rec["history"] or backup.name(b.point) != plan["parent"]:
        raise ValueError("Changed checkpoint")
    return a, b, Intervals(b.problem.data)


def inspect(s, source, lock):
    home, rec, plan = _bound(s, source, lock)
    entry = {"base": p.digest(rec), "action": plan["search"]["action"]}
    if not plan["search"]["seeds"]:
        return entry
    ctx = _context(s, rec, plan)
    _, b, ev = ctx
    focus = ev.missing(edges(b.point["model"]))
    if ports.eligible(b.problem, ev, b.point)["action"] != "offer":
        raise ValueError("Unexpected intervention")
    slate = plan["search"]
    vectors = _materialize(b, ev, slate)
    rejected = {k: blocked(ev, focus, v) for k, v in vectors.items()}
    booking = allocate(slate, rejected, int(plan["reserved"] is not None))
    deletion = {}
    for arm in PRECISIONS:
        _, old, slots = trial.authenticated(home, rec, arm)
        deletion[arm] = _choose(ctx, old, slots, booking["survivors"], {})
    return entry | {
        "ranked": len(slate["ranked"]),
        "booking": booking,
        "blocked": {k: v for k, v in rejected.items() if v},
        "added": {i: vectors[k] for i, k in booking["refill"].items()},
        "deletion_only": deletion,
    }


def qualify(s, source, lock, dest, entry, pin, verify):
    if not entry["added"]:
        raise ValueError("No new work authorized")
    home, rec, plan = _bound(s, source, lock)
    ctx = _context(s, rec, plan)
    _, b, ev = ctx
    booking = entry["booking"]
    if entry["base"] != p.digest(rec):
        raise ValueError("Changed menu")
    results = {}
    points = {}
    for arm in PRECISIONS:
        _, old, slots = trial.authenticated(home, rec, arm)
        fine = arm.endswith("_fine")
        added = {}
        pins = {}
        for key, raw in sorted(entry["added"].items(), reverse=verify):
            if (
                key not in booking["removed"]
                or Seed(**raw).identity() != booking["refill"][key]
            ):
                raise ValueError("Changed replacement start")
            v = local.attempt(
                dest,
                b,
                ev,
                pin,
                int(key),
                raw,
                improve=True,
                fine=fine,
                verify=verify or fine,
            )
            if fine and points[key] != v["receipt"]:
                raise ValueError("Different optimization under precision review")
            points[key] = v["receipt"]
            added[key] = v
            pins[key] = p.save(dest / arm / (key + ".json"), v, verify=verify)
        outcome = _choose(ctx, old, slots, booking["survivors"], added)
        results[arm] = {
            "selected": outcome,
            "new_work": local.totals(list(added.values())),
            "files": pins,
        }
    return results


def run(
    public, base, routed, primary, pin, source, dest, *, enrolled=None, verify=False
):
    """Census or strictly gated new work. The method never reads a test request."""
    if (
        ids.sha(ids.PROJECT / "docs/PHASE_C_INTEGRATED_REVISION_MASK_PLAN.md") != PIN
        or dest.is_symlink()
        or any(
            dest.resolve().is_relative_to(k.resolve())
            for k in (public, base, routed, primary, source)
        )
    ):
        raise ValueError("Protocol or output mismatch")
    lock = p.load(source / "lock.json", BASE)
    registration = p.load(source / "registration.json", lock["registration"])
    code = {k: v for k, v in registration["code"].items() if k != "recheck"}
    if code != trial.sources() or registration["history"] != pin:
        raise ValueError("Changed training code")
    tag = p.save(
        dest / "plan.json",
        {
            "base": BASE,
            "registration": PIN,
            "history": pin,
            "code": ids.sha(Path(__file__)),
            "certificate": ids.sha(Path(masked.__file__)),
        },
        verify=verify or bool(enrolled),
    )
    tasks = archive.assignments(public, base, routed, primary, pin)
    if set(lock["tasks"]) != {s.name for s in tasks}:
        raise ValueError("Partial assignment list")
    if enrolled:
        ledger = p.load(dest / "census.json", enrolled)
        if ledger["plan"] != tag or set(ledger["jobs"]) != set(lock["tasks"]):
            raise ValueError("Wrong census")
    jobs = {}
    counts = Counter()
    for s in tasks[:: -1 if verify else 1]:
        home = dest / "jobs" / s.name
        if enrolled:
            item = ledger["jobs"][s.name]
            study = p.load(home / "start.json", item)
            if not study.get("added"):
                jobs[s.name] = {"unchanged_census": item}
                continue
            output = qualify(s, source, lock, home, study, item, verify)
            jobs[s.name] = {
                "decision": p.save(
                    home / "result.json",
                    {"start": item, "outcomes": output},
                    verify=verify,
                )
            }
            counts.update(changed=len(study["added"]))
        else:
            info = inspect(s, source, lock)
            jobs[s.name] = p.save(
                home / "start.json", info | {"plan": tag, "name": s.name}, verify=verify
            )
            counts.update({info["action"]: 1})
            if "booking" in info:
                counts.update(
                    vacancies=len(info["booking"]["removed"]),
                    replacements=len(info["added"]),
                    changed=int(bool(info["added"])),
                )
    filename = "results.json" if enrolled else "census.json"
    seal = p.save(
        dest / filename,
        {"plan": tag, "census": enrolled, "jobs": jobs, "counts": dict(counts)},
        verify=verify,
    )
    return {"pin": seal, "counts": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "public",
        "base",
        "routed",
        "primary",
        "pin",
        "source",
        "dest",
        "enrolled",
    ):
        parser.add_argument(
            "--" + name,
            required=name != "enrolled",
            type=str if name in ("pin", "enrolled") else Path,
        )
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
