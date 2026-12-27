"""Test observable consequences before displaying provisional hypotheses.

An additional eligibility rule for *presentation*. A failure here cannot
promote, demote or replace either a primary forecast or an endorsement.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.effect_verifier import comparison
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_selection import policy

from . import audit

PLAN = ids.PROJECT / "docs/PHASE_C_FLOW_OBSERVABLE_CHECK.md"


def response(row: dict) -> dict:
    """Keep missing observations, missing fitted responses and reversals distinct."""
    e = row["evidence"]
    measured = e.get("expected", [])
    fitted = e.get("fitted", [])
    if (
        len(measured) != len(fitted)
        or e.get("matched", 0) != len(measured)
        or any(
            type(y) is not int or abs(y) > 1 for col in [measured, fitted] for y in col
        )
    ):
        raise ValueError("Unpaired or unsupported comparison")
    counts = Counter()
    misses = []
    for i, (x, y) in enumerate(zip(measured, fitted, strict=True)):
        if not x:
            counts["uncertain"] += 1
        elif x == y:
            counts["reproduced"] += 1
        else:
            counts["unclear" if y == 0 else "opposite"] += 1
            misses.append(i)
    if e.get("reproduced", 0) != counts["reproduced"]:
        raise ValueError("Different return count")
    known = len(measured) - counts["uncertain"]
    return {
        "citation": row.get("citation"),
        "driver": row["source"],
        "output": row["target"],
        "informative": known,
        "uncertain": counts["uncertain"],
        "reproduced": counts["reproduced"],
        "opposite": counts["opposite"],
        "unclear": counts["unclear"],
        "failed_steps": misses,
        "demonstrated": bool(known and not misses),
    }


def screen(candidate: policy.Candidate) -> dict:
    consequences = [
        response(f)
        for f in candidate.findings
        if f["role"] == "required" and f["kind"] == "opposing_recovery"
    ]
    return {
        "responses": consequences,
        "admissible": all(c["demonstrated"] for c in consequences),
    }


def present(candidates: list[policy.Candidate], covered: bool) -> dict:
    """Minimize open findings only after testing the measurable consequences."""
    hits = {c.key: screen(c) for c in candidates}
    if len(hits) != len(candidates):
        raise ValueError("Repeated candidate")
    old = comparison.no_conflict(candidates, covered)
    subset = [c for c in candidates if hits[c.key]["admissible"]]
    extra = comparison.no_conflict(subset, covered)
    if any(
        c.grade("protected") == "supported" and not hits[c.key]["admissible"]
        for c in candidates
    ):
        raise ValueError("Support and measured response disagree")
    choice = extra["choice"]
    if not covered:
        status = "interpretation_gap"
    elif not candidates:
        status = "no_fit"
    elif not old["feasible"]:
        status = "all_conflict"
    elif not choice:
        status = "withheld"
    else:
        status = "supported" if choice["supported"] else "provisional"
    return {
        "status": status,
        "choice": choice,
        "previous": old["choice"],
        "feasible_before": old["feasible"],
        "feasible_after": extra["feasible"],
        "all_observations": hits,
    }


def evaluate(pool: dict, reverse: bool):
    """Ablate the provisional presentation order in a fixed decision pool."""
    candidates = []
    for name, r in sorted(pool["models"].items(), reverse=reverse):
        if r["eligible"]:
            c = policy.Candidate(
                name, r["loss"], tuple(r["cost"]), "unused", tuple(r["checks"]), ()
            )
            if c.grade("protected") != r["grade"]:
                raise ValueError("Different model evidence")
            candidates.append(c)
    result = present(candidates, pool["complete"])
    old = pool["selection"]["complete"]
    if result["previous"] != old["scientific_first"]["choice"]:
        raise ValueError("Filter changed the initial slate")
    if old["scientific"] and (
        not result["choice"] or not result["choice"]["supported"]
    ):
        raise ValueError("Removed an endorsement")
    return result


def method(receipt):
    return {
        "assessment": receipt,
        "protocol": ids.sha(PLAN),
        "version": [
            ids.sha(Path(p)) for p in (__file__, policy.__file__, comparison.__file__)
        ],
    }


def run(folder: Path, receipt: str, *, repeat: bool = False):
    _, pools, _, _ = audit.load(folder, receipt)
    root = folder / "observable"
    with _lock(root):
        stamp = ids.write(root / "method.json", method(receipt))[ids.DIGEST]
        jobs = {}
        for key, pool in sorted(pools.items(), reverse=repeat):
            path = root / "pools" / (key + ".json")
            identity = ids.content_hash([stamp, key])
            if repeat:
                ids.read(
                    path,
                    ids.content_hash({"plan": identity, "value": evaluate(pool, True)}),
                )
            else:
                locks.stage(
                    path.parent, key, identity, lambda pool=pool: evaluate(pool, False)
                )
            jobs[key] = ids.sha(path)
        if ids.content_hash(method(receipt)) != stamp:
            raise ValueError("Method changed")
        digest = ids.write(root / "index.json", {"method": stamp, "jobs": jobs})[
            ids.DIGEST
        ]
        if repeat:
            ids.write(root / "repeat.json", {"index": digest})
    return digest


def load(folder: Path, receipt: str, digest: str, pools: dict) -> dict:
    root = folder / "observable"
    ids.read(root / "repeat.json", ids.content_hash({"index": digest}))
    index = ids.read(root / "index.json", digest)
    ids.read(root / "method.json", index["method"])
    if (
        index["jobs"].keys() != pools.keys()
        or ids.content_hash(method(receipt)) != index["method"]
    ):
        raise ValueError("Changed decision comparison")
    result = {}
    for key, sha in index["jobs"].items():
        path = root / "pools" / (key + ".json")
        if ids.sha(path) != sha:
            raise ValueError("Changed supplementary assessment")
        result[key] = sealed_read(path)["value"]
        if result[key] != evaluate(pools[key], False):
            raise ValueError("Unreproducible decision")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("receipt")
    cli.add_argument("--verify", dest="repeat", action="store_true")
    print(run(**vars(cli.parse_args())))
