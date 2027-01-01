"""Authenticate the four training stages. No schedule or evaluation readers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import trials
from scripts.integration_audit import panel
from scripts.model_discovery import inputs
from scripts.robust_transfer import backup, menu, solver
from scripts.scratch_transfer import registry, training


@dataclass(frozen=True)
class Sequence:
    """Exactly one public training job. Identifiers never enter a model decision."""

    name: str
    packet: Path
    request: Path
    identity: dict
    base: Path
    routed: Path
    final: Path
    pins: dict


def assignments(public, base, routed, primary, pin) -> list[Sequence]:
    if not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("Require an external training commitment")
    lock = p.load(primary / "training/lock.json", pin)
    items = registry.cases(public, lock["manifest"])
    reps = sorted(
        arm.split(".")[1] for arm in lock["arms"] if arm.startswith("combined.")
    )
    if (
        not reps
        or len(reps) != len(set(reps))
        or not all(re.fullmatch(r"s[0-9]+", r) for r in reps)
    ):
        raise ValueError("Missing or invalid training repetitions")
    jobs = []
    for key, item in items.items():
        known = registry.packet_identity(public, item)
        packet, request = registry.public_paths(public, item)
        for rep in reps:
            name = f"{key}/{rep}"
            jobs.append(
                Sequence(
                    name,
                    packet,
                    request,
                    known,
                    *(d / "fits" / name for d in (base, routed, primary)),
                    lock["jobs"][name],
                )
            )
    if {j.name for j in jobs} != {k for k, v in lock["jobs"].items() if v["primary"]}:
        raise ValueError("Incomplete or extra training jobs")
    return jobs


@dataclass(frozen=True)
class Parent:
    """A selected point, protections, and the opportunities already consumed."""

    problem: inputs.Problem
    pool: dict
    keep: list[dict]
    point: dict | None
    attempts: list[dict]


@dataclass(frozen=True)
class Archived:
    before: Parent
    base: dict
    library: dict
    final: dict
    reference: dict
    seals: dict


def current(sequence: Sequence) -> Archived:
    s = sequence
    rep = s.name.split("/")[-1]
    m = s.pins["models"]
    problem = inputs.load(s.packet, s.request)
    base = ids.read(s.base / "frozen/result.json", m["frozen." + rep])
    pool = ids.read(s.base / "frozen/initial/pool.json", base["pool"])
    lib = ids.read(s.base / "library/result.json", m["library." + rep])
    screen = training.screen_at(s.base / "library", lib)
    keep = menu.commitments(screen, lib)
    route = p.load(s.routed / "models/routed.json", m["routed." + rep])
    extra = p.load(s.routed / "result.json", route["result"])
    r = extra["decisions"]["routed"]
    attempts = [extra["slots"][v] for v in r["slots"]]
    point = trials.best(lib["selected"], attempts) if attempts else lib["selected"]
    arm = "combined." + rep
    final = p.load(s.final / "result.json", s.pins["result"])
    saved = p.load(s.final / "models/combined.json", m[arm])
    order = backup.verify(saved)
    if (
        problem.identity != s.identity
        or any(
            k["inputs"] != s.identity or k["packet"] != s.packet.name
            for k in (base, lib, route, saved)
        )
        or lib["parent"] != base[ids.DIGEST]
        or extra["library"] != lib[ids.DIGEST]
        or route["arm"] != "routed." + rep
        or r["selected"] != point
        or route["selected"] != point
        or route["supported"] != menu.supported(problem, point)
        or final["parent"] != backup.name(point)
        or final["assignment"] != s.pins["assignment"]
        or saved["arm"] != arm
        or saved["mode"] != "combined"
        or saved["result"] != s.pins["result"]
        or saved["primary"] != s.pins["primary"][arm]
        or order != s.pins["replacements"][arm]
        or saved["selected"] != menu.choice(final["panel"], point, "compact")
        or len(attempts) > 3
        or final["decisions"]["combined"]
        != {
            "primary": saved["primary"],
            "supported": saved["supported"],
            "replacements": order,
        }
    ):
        raise ValueError("Inconsistent ancestry, decision or service order")
    for a in attempts:
        if a["source"] != "graph":
            continue
        panel._attempt(s.routed, a, plan=extra["registration"])
    seals = {
        key: m[key + "." + rep] for key in ("frozen", "library", "routed", "combined")
    }
    return Archived(
        Parent(problem, pool, keep, point, attempts), base, lib, final, saved, seals
    )


def replay(a: Archived, s: Sequence) -> dict:
    """Run the original decisions with frozen receipts. Never call an optimizer."""
    b = a.before
    for point in (a.library["selected"], b.point):
        if point:
            backup.authenticate(b.problem, point)
    runner = solver.Search(b.problem, s.final, a.final["assignment"], verify=True)
    check = menu.calculate(runner, b.point, b.keep, compact_only=True)
    old = a.final["panel"]
    if (
        check["status"] != old["status"]
        or check["arms"] != {k: v for k, v in old["arms"].items() if k == "compact"}
        or any(old["slots"][k] != v for k, v in check["slots"].items())
        or any(old[k] != check[k] for k in ("proposal", "cap", "cuts") if k in check)
    ):
        raise ValueError("Passive diagnostic changed a fit or guard")
    # Re-evaluate the existing numerical backup's rank. It is already fitted.
    bank = backup.collection(b.problem, b.pool, [*b.keep, b.point])
    policy = backup.package(
        b.problem, b.point, check, "combined", bank, a.final["numeric"]
    )
    if any(a.reference[k] != v for k, v in policy.items()):
        raise ValueError("Passive diagnostic changed a model or fallback")
    return policy
