"""Matched late interventions. Construction never sees the evaluation designs."""

from __future__ import annotations

from dataclasses import asdict

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.protected_functions import diagnosis
from scripts.robust_transfer import backup, menu, solver, surgery
from scripts.verification_feedback import solver as cache

from . import admission, checks, ports, ranking, recovery
from .archive import Parent
from .intervals import Intervals

ARMS = ("reference", "numerical", "structural", "joint", "numerical_fine", "joint_fine")
FIELDS = ("mode", "selected", "primary", "supported", "alternatives")


def raw_slots(panel):
    return [
        panel["slots"][k] for k in panel["arms"].get("compact", {}).get("attempts", [])
    ]


def proposals(b: Parent, ev, reserved):
    """One fixed menu for both numerical methods, including the shared slot."""
    invite = ports.eligible(b.problem, ev, b.point)
    if invite["action"] != "offer":
        return {"action": invite["action"], "seeds": []}
    if reserved and reserved["admissible"] and reserved["seed"]["link"]:
        return {"action": "successful_direct", "seeds": []}
    existing = [
        surgery.Seed(v["model"], v["initial"]["theta"], v["addition"]).identity()
        for v in b.attempts
        if v["source"] == "graph"
    ]
    if reserved:
        existing.append(surgery.Seed(**reserved["seed"]).identity())
    return ranking.choose(b.problem, ev, b.point, 3 - int(bool(reserved)), existing)


def previous(slot):
    """A charged trial from the original, independently authenticated policy."""
    return {
        k: slot[k]
        for k in ("slot", "seed", "stamp", "receipt", "work", "admissible", "reasons")
    } | {
        "original": True,
        "checkpoints": [],
        "extra_precision": 0,
        "ablations": len(slot["ablation"]),
        "reviews": int(slot["review"] is not None),
    }


def totals(slots):
    return {
        "slots": len(slots),
        "calls": sum(v["work"]["calls"] for v in slots),
        "audits": sum(v["work"]["audits"] for v in slots),
        "extra_precision": sum(v["extra_precision"] for v in slots),
        "ablations": sum(v["ablations"] for v in slots),
        "reviews": sum(v["reviews"] for v in slots),
    }


def routable(point, b, catalog, numeric):
    return {
        "mode": "combined",
        "selected": point,
        "primary": backup.name(point),
        "supported": menu.supported(b.problem, point),
        "alternatives": backup.order("combined", point, catalog, numeric),
    }


def proposals_lock(home, b, reg, direct, old, ranked, verify):
    if (
        len(b.attempts) > 3
        or len(old) > 3
        or len(ranked["seeds"]) + int(direct is not None) > 3
    ):
        raise ValueError("Extra budget")
    return p.save(
        home / "starts.json",
        locks.plain(
            {
                "registration": reg,
                "parent": backup.name(b.point),
                "guards": [backup.name(v) for v in b.keep],
                "previous": [v["receipt"] for v in b.attempts],
                "reserved": direct and previous(direct),
                "original": [v["seed"] for v in old],
                "search": ranked,
            }
        ),
        verify=verify,
    )


def attempt(home, b, ev, plan, slot, raw, *, improve, fine, verify):
    seed = surgery.Seed(**raw)
    # The extra precision arm never changes the trajectory solver or starts.
    stamp = p.digest([plan, asdict(seed), slot if improve else "ordinary"])

    def solve():
        return (
            recovery.run(ev, b.point, b.keep, seed, slot)
            if improve
            else solver.run(ev.t, seed)
        )

    obj = cache.cached(home / "fits", stamp, solve, verify=verify)
    if obj["plan"] != stamp:
        raise ValueError("Stale optimization")
    points = admission.endpoints(b, ev, seed, obj, f"fit-{slot}", fine=fine)
    return {
        "slot": slot,
        "seed": raw,
        "receipt": obj[ids.DIGEST],
        "stamp": stamp,
        "work": obj["work"],
        "progress": obj["progress"],
        "method": obj.get("method"),
        "original": False,
        "checkpoints": points,
        "extra_precision": sum(len(v["refinement"]) for v in points),
        "ablations": sum(len(v["ablation"]) for v in points),
        "reviews": sum(v["review"] is not None for v in points),
    }


def select(
    home,
    plan,
    b,
    ev,
    first,
    starts,
    catalog,
    numeric,
    *,
    improve=True,
    fine=False,
    verify,
):
    """An arm can only consider endpoints it paid for, or its untouched parent."""
    slots = [previous(first)] if first else []
    options = [first] if first else []
    for i, s in enumerate(starts, start=len(slots)):
        v = attempt(home, b, ev, plan, i, s, improve=improve, fine=fine, verify=verify)
        slots.append(v)
        options.extend(v["checkpoints"])
    if len(slots) > 3:
        raise ValueError("Over budget")
    best = solver.choose(b.point, options)
    policy = routable(best, b, catalog, numeric)
    return policy, slots


def record(home, arm, plan, b, ev, policy, slots, *, verify):
    """Record all failures alongside the selected route and deployment reserve."""
    if any(a["work"]["calls"] > 108 or a["work"]["audits"] > 2 for a in slots):
        raise ValueError("Over budget")
    replacements = backup.verify(policy)
    selected = policy["selected"]
    if policy["supported"] != menu.supported(b.problem, selected) or (
        menu.supported(b.problem, b.point) and not policy["supported"]
    ):
        raise ValueError("Support mismatch")
    audit = checks.collect(ev, selected, before=b.point)
    tag = home / "arms" / arm
    slots_pins = [
        p.save(tag / f"slot-{i}.json", v, verify=verify) for i, v in enumerate(slots)
    ]
    model = p.save(tag / "model.json", policy, verify=verify)
    body = {
        "policy": arm,
        "plan": plan,
        "model": model,
        "primary": policy["primary"],
        "alternatives": replacements,
        "supported": policy["supported"],
        "evidence": audit,
        "slots": slots_pins,
        "work": totals(slots),
    }
    return p.save(tag / "decision.json", locks.plain(body), verify=verify)


def matched(home, reg, b, panel, numeric, reference, *, verify):
    """Factorial comparison downstream of identical previous assignments."""
    ev = Intervals(b.problem.data)
    old = raw_slots(panel)
    direct = (
        old[0] if old and not any(v["source"] == "graph" for v in b.attempts) else None
    )
    ranked = proposals(b, ev, direct)
    plan = proposals_lock(home, b, reg, direct, old, ranked, verify)
    old_policy = {k: reference[k] for k in FIELDS}
    inherited = [previous(v) for v in old]
    catalog = None
    signatures = {}
    for arm in ARMS:
        if arm == "reference" or not ranked["seeds"]:
            policy, slots = old_policy, inherited
        else:
            if catalog is None:
                catalog = backup.collection(b.problem, b.pool, [*b.keep, b.point])
            original = arm.startswith("numerical")
            start = old[0] if original else direct
            seeds = [v["seed"] for v in old[1:]] if original else ranked["seeds"]
            policy, slots = select(
                home,
                plan,
                b,
                ev,
                start,
                seeds,
                catalog,
                numeric,
                improve=arm != "structural",
                fine=arm.endswith("_fine"),
                verify=verify,
            )
        signatures[arm] = record(home, arm, plan, b, ev, policy, slots, verify=verify)
    return {"plan": plan, "action": ranked["action"], "arms": signatures}


def deploy_joint(home, reg, b, numeric, *, verify):
    """One deployable policy. Never compute ordinary rival arms to choose an edit."""
    search = solver.Search(b.problem, home / "legacy", reg, verify)
    t = b.problem.data
    ev = Intervals(t)
    first = None
    if ports.eligible(b.problem, ev, b.point)["action"] == "offer" and not any(
        v["source"] == "graph" for v in b.attempts
    ):
        base = surgery.Seed.parent(b.point)
        note = diagnosis.audit(t, base.model, b.point["result"]["loss"])
        add, _ = surgery.direct(b.problem, base, note)
        first = search.trial(
            "base-0" if add is base else "link-0", add, b.point, b.keep
        )[0]
    rank = proposals(b, ev, first)
    catalog = backup.collection(b.problem, b.pool, [*b.keep, b.point])
    if rank["seeds"]:
        plan = proposals_lock(home, b, reg, first, [], rank, verify)
        policy, slots = select(
            home, plan, b, ev, first, rank["seeds"], catalog, numeric, verify=verify
        )
    else:
        # If we already charged a direct trial, the immutable cache returns it.
        panel = menu.calculate(search, b.point, b.keep, compact_only=True)
        old = raw_slots(panel)
        if first and first != old[0]:
            raise ValueError("Direct fit changed under continuation")
        plan = proposals_lock(home, b, reg, first, old, rank, verify)
        policy = backup.package(b.problem, b.point, panel, "combined", catalog, numeric)
        slots = [previous(v) for v in old]
    seal = record(home, "joint", plan, b, ev, policy, slots, verify=verify)
    return {"plan": plan, "action": rank["action"], "arms": {"joint": seal}}
