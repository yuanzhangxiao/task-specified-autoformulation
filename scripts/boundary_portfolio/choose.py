"""Combine previously promoted services, then try one proof-only amendment."""

from __future__ import annotations

from math import isfinite

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_admission import edits, local, policy
from scripts.robust_transfer import backup, menu, solver

from . import approve

COPIED = (policy.PRIOR, "levels", policy.PRIMARY)
POOL = "pool"
PRIMARY = "terminal"
ARMS = (*COPIED, POOL, PRIMARY)


def rank(offers: list[dict]):
    """Retain support and provenance when resolving duplicates and narrow ties."""
    if not offers:
        return None
    supported = any(c["supported"] for c in offers)
    valid = [q for q in offers if q["supported"] == supported]
    if any(not isfinite(q[k]) or q[k] < 0 for k in ("group", "loss") for q in valid):
        raise ValueError("Invalid prior score")
    unique = {}
    for q in sorted(valid, key=lambda r: (r["group"], r["slot"], r["arm"])):
        unique.setdefault(q["service"], q)
    best = min(v["group"] for v in unique.values())
    keep = [v for v in unique.values() if v["group"] <= best + solver.tolerance(best)]
    return min(
        keep,
        key=lambda v: (
            v["size"],
            v["group"],
            v["loss"],
            v["identity"],
            v["slot"],
            v["arm"],
        ),
    )


def _offers(problem, services, completion):
    ids.exact(services, set(policy.ARMS))
    ids.exact(completion["winners"], set(policy.ARMS))
    base = services[policy.PRIOR]
    if completion["incumbent"] != p.digest(base):
        raise ValueError("Changed incumbent")
    for arm in policy.ARMS:
        service = services[arm]
        backup.verify(service)
        point = service["selected"]
        promotion = completion["winners"][arm]
        if service["supported"] != menu.supported(problem, point) or bool(
            promotion
        ) != (service != base):
            raise ValueError("Changed prior decision")
        if not promotion:
            continue
        k = promotion["family"]
        stratum = local.label(policy.PRIMARY if arm == edits.FIXED else arm, k)
        score = completion["eligible"][stratum]
        if (
            "full" not in completion
            or point["slot"] != promotion["slot"]
            or point["source"] != k
            or (arm == edits.FIXED and k != edits.FIXED)
            or score != completion["comparison"][stratum]["score"]
            or not point["admissible"]
            or point["rejected"]
            or not point["boundary"]["verified"]
            or not backup.protects(base["selected"], point)
            or (base["supported"] and not service["supported"])
        ):
            raise ValueError("Unqualified previous option")
        yield {
            "arm": arm,
            "group": score,
            "stratum": stratum,
            "slot": point["slot"],
            "identity": backup.identity(point),
            "service": p.digest(service),
            "supported": service["supported"],
            "size": list(solver.size(point)),
            "loss": point["result"]["loss"],
        }


def apply(problem, services, completion):
    """No rejected fit or decision from another assignment is an option."""
    offers = list(_offers(problem, services, completion))
    winner = rank(offers)
    key = winner["arm"] if winner else policy.PRIOR
    pool = services[key]
    if winner or "full" not in completion:
        answer = pool
        report = {"status": "prior_promotion" if winner else "not_invited"}
    else:
        answer, report = approve.attempt(problem, pool)
    changed = answer != pool
    if changed != (report["status"] == "certified") or (
        changed and answer["selected"]["source"] != "terminal"
    ):
        raise ValueError("Unrecorded change")
    result = {k: services[k] for k in COPIED} | {POOL: pool, PRIMARY: answer}
    return result, locks.plain(
        {
            "previous": p.digest(completion),
            "prior_action": completion["action"],
            "prior_work": completion["work"],
            "invited": "full" in completion,
            "offers": offers,
            "pool": key,
            "derived": changed,
            "terminal": report,
            "winners": {
                k: (s["selected"]["slot"] if s != services[policy.PRIOR] else None)
                for k, s in result.items()
            },
        }
    )
