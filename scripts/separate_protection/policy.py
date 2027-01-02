"""Three bounded optimizations and two nested rules on their exact checkpoints."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.function_revision import optimize
from scripts.graph_completion import review
from scripts.graph_release import locks
from scripts.robust_transfer import backup, solver
from scripts.robust_transfer.surgery import Seed
from scripts.verification_feedback import solver as cache

from . import admission, search

PRIOR = "prior"
PRIMARY = "protected"
OPTIONS = {
    "levels": ("levels", False),
    "joint": ("joint", False),
    "screen": ("joint", True),
    "guided": ("guided", False),
    PRIMARY: ("guided", True),
}
ARMS = (PRIOR, *OPTIONS)
PAIRS = (
    (PRIMARY, PRIOR),
    (PRIMARY, "joint"),
    ("screen", "joint"),
    (PRIMARY, "guided"),
    (PRIMARY, "screen"),
    ("guided", "joint"),
    ("levels", PRIOR),
    (PRIMARY, "levels"),
)


def eligible(study: admission.Review):
    return not admission.adequate(study.metrics, study.anchor.captures)


def receipt(study: admission.Review, version: str, seed: Seed) -> dict:
    """No prospective design, solution from another assignment or case key."""
    t = study.problem.data
    return locks.plain(
        {
            "method": version,
            "data": p.digest([t.brief.task.model_dump(mode="json"), t.rows]),
            "start": seed.identity(),
            "blocks": [asdict(block) for block in study.history[2]]
            if study.history
            else [],
            "limits": asdict(study.ref),
            "split": p.digest(locks.plain(study.anchor.describe())),
        }
    )


def _attempt(study, f, coords, name, code, folder, verify):
    def compute():
        return search.solve(study.anchor, f, coords, study.ref, name)

    stamp = p.digest([code, name])
    raw = cache.cached(folder, stamp, compute, verify=verify)
    if raw["plan"] != stamp or raw["objective"] != name:
        raise ValueError("Numerical evidence belongs to another invitation")
    timing = folder / "times" / (stamp + ".json")
    if timing.exists():
        times = p.load(timing)
        if times["fit"] != raw[p.SEAL] or times["seconds"] < 0:
            raise ValueError("Mismatched charge")
    t = study.problem.data
    solver._check(t, Seed.parent(study.service["selected"]), raw)
    trials = [study.qualify(a, f"{name}-{i}") for i, a in enumerate(raw["audits"])]
    info = {
        k: raw[k]
        for k in (
            "objective",
            "status",
            "plan",
            "progress",
            "optimality",
            "work",
            "first_stable",
            "best_stable",
        )
    }
    return info | {
        "receipt": raw[p.SEAL],
        "endpoints": trials,
        "checks": {
            "reviews": sum("review" in a["point"] for a in trials),
            "probes": sum(
                len(study.designs) for a in trials if a["probes"] is not None
            ),
            "removals": sum(
                len(a["point"].get("ablation", ()))
                + int("removal" in a.get("inherited", {}))
                for a in trials
            ),
        },
    }


def apply(
    problem,
    service: dict,
    store: Path,
    version: str,
    *,
    history=None,
    verify: bool = False,
):
    """A failed numerical recheck always leaves the incumbent available."""
    routes = dict.fromkeys(ARMS, service)
    record = {
        "invited": False,
        "original": p.digest(service),
        "attempts": {},
        "winners": dict.fromkeys(ARMS),
    }
    ev, reason = admission.scope(problem, service)
    if ev is None:
        return routes, record | {"status": reason}
    if service["selected"].get("removal") and history is None:
        # Some earlier refits have a tied or deleted block with no recoverable
        # chart in this version of the downstream interface.
        return routes, record | {"status": "unavailable_amendment_chart"}
    study = admission.Review.start(problem, service, ev, history)
    record["prior"] = study.receipt()
    if not eligible(study):
        return routes, locks.plain(record | {"status": "already_accurate"})
    point = service["selected"]
    try:
        f, coords, delta = search.coordinates(
            problem.data, point, history[1:] if history else None
        )
    except optimize.FAILURES as exc:
        return routes, locks.plain(
            record
            | {
                "status": "coordinate_failure",
                "detail": type(exc).__name__,
            }
        )
    config = receipt(study, version, Seed.parent(point))
    work = {
        name: _attempt(study, f, coords, name, config, store, verify)
        for name in search.SEARCHES
    }
    record.update(
        invited=True, attempts=work, start_error=delta, design=config, status="assessed"
    )
    for arm, (name, strict) in OPTIONS.items():
        winner = admission.choose(work[name]["endpoints"], separate=strict)
        if winner is None:
            continue
        trial = review.package(problem, service, winner)
        if (
            trial["alternatives"] != service["alternatives"]
            or (not trial["supported"] and service["supported"])
            or not backup.protects(point, winner)
            or any(winner[k] != locks.plain(point[k]) for k in ("model", "addition"))
        ):
            raise ArithmeticError("Changed graph, commitment or backup order")
        routes[arm] = trial
        record["winners"][arm] = winner["slot"]
    return routes, locks.plain(record)
