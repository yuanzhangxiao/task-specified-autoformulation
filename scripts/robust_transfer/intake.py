"""Recount coefficient-free screens at the original, charged fitting queue."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.protected_functions import enrollment
from scripts.protected_functions import issue as previous
from scripts.verification_feedback import solver

from . import models, study

PLAN = ids.PROJECT / "docs/PHASE_C_ROBUST_TRANSFER_INTAKE.md"
PIN = "adc7b5e2783e89b8300d8162b46389da461b429e0caebb14a677cb60760d7d27"


def project(t, nomination: str, slots: dict) -> dict:
    """No fitted results, order information or eventual selection enter this step."""
    records = {}
    cache = {}
    for key, item in slots.items():
        both = {"model", "readout"}.intersection(item)
        if len(both) != 1:
            raise ValueError("Ambiguous equation type")
        floor = None
        if "model" in item:
            model = item["model"]
            token = ids.content_hash(model)
            if token not in cache:
                cache[token] = models.floor(t, model)
            floor = cache[token]
        records[key] = {
            "stamp": ids.content_hash([nomination, solver.recipe(item)]),
            "targets": floor,
        }
    return records


def above(bound: float, previous_loss: float | None) -> bool:
    return previous_loss is not None and bound - previous_loss > max(
        1e-11, 1e-10 * previous_loss
    )


def account(projected: dict, costs: dict) -> tuple[dict, Counter]:
    """Compare to prior eligible losses only. Preserve charges on duplicates."""
    if projected.keys() != costs.keys():
        raise ValueError("Different requests")
    prior = supported = None
    trace, seen = {}, {}
    counts = Counter(jobs=1)
    for key in sorted(projected):
        row, cost = projected[key], costs[key]
        stamp, targets = row["stamp"], row["targets"]
        first = stamp not in seen
        if stamp != cost["stamp"] or seen.setdefault(stamp, cost) != cost:
            raise ValueError("Inconsistent request identity")
        ok = not cost["issues"]
        loss, calls = cost["loss"], cost["calls"]
        if ok and (loss is None or not math.isfinite(loss) or loss < 0):
            raise ValueError("Invalid qualified loss")
        if type(calls) is not int or calls < 0:
            raise ValueError("Invalid objective count")
        trace[key] = {
            "first": first,
            "prior": prior,
            "supported": supported,
            "qualified": ok,
            "calls": calls,
        }
        counts.update(
            charged=1, unique=int(first), calls=first * calls, qualified=int(ok)
        )
        if targets is None:
            counts["readout"] += 1
        else:
            bound = math.fsum(targets.values())
            if (
                not math.isfinite(bound)
                or bound < 0
                or (ok and bound > loss + 1e-10 * max(1.0, loss))
            ):
                raise ValueError("Invalid structural floor or loss below it")
            counts.update(
                ode=1,
                ode_qualified=int(ok),
                ode_unique=int(first),
                ode_calls=first * calls,
                positive=int(bound > 1e-11),
                over_tolerance=int(bound > 0.10),
                compared=int(prior is not None),
                compared_supported=int(supported is not None),
            )
            trace[key]["floor"] = bound
            for name, cutoff in (
                ("dominated", prior),
                ("dominated_supported", supported),
            ):
                worse = above(bound, cutoff)
                trace[key][name] = worse
                counts[name] += int(worse)
                counts[name + "_unique"] += int(worse and first)
                counts[name + "_calls"] += calls * int(worse and first)
                counts[name + "_qualified"] += int(worse and ok)
        if ok:
            prior = loss if prior is None else min(prior, loss)
            if cost["assessment"] == "supported":
                supported = loss if supported is None else min(supported, loss)
    counts["jobs_with_dominated"] = int(counts["dominated"] > 0)
    counts["jobs_with_positive"] = int(counts["positive"] > 0)
    return trace, counts


def run(
    panel: Path, reference: Path, protected: Path, root: Path, pin: str, *, verify=False
) -> dict:
    """Rebuild the blind projection journal before joining any cost records."""
    if ids.sha(PLAN) != PIN or any(
        root.resolve().is_relative_to(v.resolve())
        for v in (panel, reference, protected)
    ):
        raise ValueError("Check registration or use a separate folder")
    _, original, jobs = previous.load_lock(panel, reference, protected, pin)
    origin = p.save(
        root / "origin.json",
        {
            "prior": pin,
            "protocol": PIN,
            "code": ids.sha(Path(__file__)),
            "services": study.version(),
        },
        verify=verify,
    )
    if verify:
        jobs = list(reversed(jobs))
    pending = {}
    for j in jobs:
        base, _, _ = enrollment.original(j, original["jobs"][j.name])
        folder = j.home / "frozen/initial"
        pool = ids.read(folder / "pool.json", base["pool"])
        nomination = pool["nominations"]
        proposals = ids.read(folder / "nominations.json", nomination)
        rows = project(training.receive(j.packet), nomination, proposals["slots"])
        dest = root / "jobs" / j.name
        journal = p.save(
            dest / "projection.json",
            {
                "origin": origin,
                "packet": j.commitment,
                "nominations": nomination,
                "slots": rows,
            },
            verify=verify,
        )
        pending[j.name] = (dest, journal, pool, j.rep is None)
    tags = {}
    aggregate = {"algorithm": Counter(), "hybrid": Counter()}
    for name, (dest, journal, pool, deterministic) in pending.items():
        rows = p.load(dest / "projection.json", journal)["slots"]
        trace, counts = account(rows, pool["costs"])
        if (
            counts["charged"] != pool["charged"]
            or counts["unique"] != pool["computed"]
            or counts["qualified"] != pool["eligible"]
        ):
            raise ValueError("Budget or qualification mismatch")
        group = "algorithm" if deterministic else "hybrid"
        tags[name] = p.save(
            dest / "comparison.json",
            {
                "projection": journal,
                "pool": pool[ids.DIGEST],
                "group": group,
                "slots": trace,
                "summary": dict(counts),
            },
            verify=verify,
        )
        aggregate[group].update(counts)
    result = {k: dict(c) for k, c in aggregate.items()}
    seal = p.save(
        root / "summary.json", {"origin": origin, "jobs": tags, **result}, verify=verify
    )
    return {"audit": seal, **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("panel", "reference", "protected", "root"):
        parser.add_argument(field, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--verify", action="store_true")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
