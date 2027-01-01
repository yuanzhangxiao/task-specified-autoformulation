"""Reproduce the two precision arms from a committed cache without a new solve."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.robust_transfer import backup

from . import admission, archive, local, trial
from .intervals import Intervals


def replaced():
    """Prove the intended parameter-binding patch is the sole code difference."""
    changed = Path(admission.__file__).read_bytes()
    new = (
        b"resolution.review(\n"
        b'                p, replace(seed, theta=result["theta"]), result\n'
        b"            )"
    )
    if changed.count(new) != 1:
        raise ValueError("Unexpected patch")
    return hashlib.sha256(
        changed.replace(new, b"resolution.review(p, seed, result)")
    ).hexdigest()


def verify_code(old):
    patched = trial.sources()
    if old != {**patched, "active": patched["active"] | {"admission": replaced()}}:
        raise ValueError("Different original executable")
    return patched | {"recheck": ids.sha(Path(__file__))}


def _copy(source, target, slots, verify):
    for v in slots:
        if v["original"]:
            continue
        path = Path("fits") / (v["stamp"] + ".json")
        obj = ids.read(source / path, v["receipt"])
        if not verify:
            ids.write(target / path, {k: x for k, x in obj.items() if k != ids.DIGEST})
        ids.read(target / path, v["receipt"])


def _replay(args):
    s, old, home, entry, registration, verify = args
    record = p.load(old / "receipt.json", entry["decision"])
    if (
        record["input"] != s.identity
        or record["job"] != s.name
        or record["pins"] != p.digest(s.pins)
    ):
        raise ValueError("Incorrect old assignment")
    trial.summary(old, record)
    plan = p.load(old / "starts.json", record["plan"])
    p.save(home / "starts.json", plan, verify=verify)
    a = archive.current(s)
    b = a.before
    ev = Intervals(b.problem.data)
    old_slots = local.raw_slots(a.final["panel"])
    if plan["parent"] != backup.name(b.point) or record["history"] != a.seals:
        raise ValueError("Changed inherited decisions")
    seals = {}
    catalog = None
    for arm in local.ARMS:
        _, m, slots = trial.authenticated(old, record, arm)
        _copy(old, home, slots, verify)
        corrected = arm.endswith("_fine") and plan["search"]["seeds"]
        if corrected:
            if catalog is None:
                catalog = backup.collection(b.problem, b.pool, [*b.keep, b.point])
            first = old_slots[0] if slots[0]["original"] else None
            previous = [v["seed"] for v in slots if not v["original"]]
            before = [v["receipt"] for v in slots]
            m, slots = local.select(
                home,
                record["plan"],
                b,
                ev,
                first,
                previous,
                catalog,
                a.final["numeric"],
                fine=True,
                verify=True,
            )
            if before != [v["receipt"] for v in slots]:
                raise ValueError("Different vectors at precision recheck")
        seals[arm] = local.record(
            home, arm, record["plan"], b, ev, m, slots, verify=verify
        )
        if not corrected and seals[arm] != record["arms"][arm]:
            raise ValueError("Changed non-refined arm")
    report = record | {
        "arms": seals,
        "correction": registration,
        "original": entry["decision"],
    }
    trial.summary(home, report)
    pin = p.save(home / "receipt.json", report, verify=verify)
    return s.name, entry | {"decision": pin}


def run(
    public, base, routed, primary, pin, old, old_pin, root, workers=1, *, verify=False
):
    if not 1 <= workers <= 8 or any(
        root.resolve().is_relative_to(v.resolve()) or root.is_symlink()
        for v in (public, base, routed, primary, old)
    ):
        raise ValueError("Choose a separate working directory")
    lock = p.load(old / "lock.json", old_pin)
    prior = p.load(old / "registration.json", lock["registration"])
    code = verify_code(prior["code"])
    jobs = archive.assignments(public, base, routed, primary, pin)
    if {s.name for s in jobs} != set(lock["tasks"]) or prior["history"] != pin:
        raise ValueError("Expected entire original roster")
    registration = p.save(
        root / "registration.json",
        prior | {"original": old_pin, "code": code},
        verify=verify,
    )
    todo = [
        (
            s,
            old / "jobs" / s.name,
            root / "jobs" / s.name,
            lock["tasks"][s.name],
            registration,
            verify,
        )
        for s in jobs[:: -1 if verify else 1]
    ]
    with ProcessPoolExecutor(workers) as pool:
        jobs = dict(pool.map(_replay, todo))
    if verify_code(prior["code"]) != code:
        raise ValueError("Method changed")
    report = lock | {
        "original": old_pin,
        "tasks": jobs,
        "registration": registration,
        "additional_fits": 0,
    }
    return p.save(root / "lock.json", report, verify=verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("public", "base", "routed", "primary", "pin", "old", "old-pin", "root"):
        parser.add_argument(
            "--" + key, type=str if key.endswith("pin") else Path, required=True
        )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    print(run(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
