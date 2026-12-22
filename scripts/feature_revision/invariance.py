"""Audit post-compilation name dependence without assuming that a winner is enough."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import blind, detached, run

from . import cohort, experiment, select


def _alias(rank, mapping):
    data = deepcopy(rank)
    for group in data["groups"]:
        if "route" in group:
            route = group["route"]["route"]
            route["driver"] = mapping[route["driver"]]
    return data


def _answer(a, mapping):
    """Unblind the comparison by role while leaving all displacements intact."""
    if not mapping or not a["selected"]:
        return a
    s = a["selected"]
    return a | {"selected": s | {"rule": experiment._rename(s["rule"], mapping)}}


def _slot(s):
    fields = (
        "calls",
        "mode",
        "objective",
        "steps",
        "coords",
        "stop",
        "extra",
        "integrations",
    )
    return {
        **{k: s[k] for k in fields},
        "checks": [
            [a["z"], a["gains"], a["nmse"], not a["violations"]] for a in s["audits"]
        ],
    }


def _trial(panel, other, name):
    parent, d1, r1, a1 = cohort.case(panel, name)
    test, d2, r2, a2 = cohort.case(other, name)
    if not parent:
        if test or d1["reason"] != d2["reason"]:
            raise ValueError("Eligibility changed after renaming")
        return {"applicable": False}
    _, _, proof, study = run.case(panel.root, panel.public, name, panel.refs[name])
    masked, claims, mapping = blind.anonymize(study, proof)
    result = {
        "applicable": True,
        "roles": len(mapping),
        "ranking": _alias(r1, mapping) == r2,
        "slots": len(a2),
        "different": sorted(
            k for k, s in a2.items() if k not in a1 or _slot(a1[k]) != _slot(s)
        ),
        "policies": {},
    }
    cache = {}

    def simulate(label, context, constraints, rule):
        ident = (label, content_hash(rule))
        if ident not in cache:
            bound = experiment._bind(context, constraints, rule)
            cache[ident] = numeric.replay(bound.team, rule["model"], rule["parts"]).y
        return cache[ident]

    for k in select.POLICIES if other.compare else (select.PRIMARY,):
        x, y = d1["decisions"][k], d2["decisions"][k]
        first = (x["selected"] or parent)["rule"]
        second = (
            y["selected"] or {"rule": experiment._rename(parent["rule"], mapping)}
        )["rule"]
        delta = abs(
            simulate("original", study, proof, first)
            - simulate("renamed", masked, claims, second)
        )
        gap = float(np.max(delta / study.sd))
        if not np.isfinite(gap):
            raise ArithmeticError("Invalid blinded replay")
        result["policies"][k] = {
            "decision": _answer(x, mapping) == y,
            "work": x["slots"] == y["slots"] and x["work"] == y["work"],
            "model": experiment._rename(first, mapping) == second,
            "trajectory_gap_sd": gap,
        }
    return result


def _verify(panel, other, name, where, pin):
    dest = where / panel.refs[name]["public"]
    with _lock(dest):
        q = locks.stage(
            dest,
            "comparison",
            content_hash([pin, name]),
            lambda: _trial(panel, other, name),
        )
    return q


def compare(root, public, source, blinded, output, workers=1, all_policies=False):
    cold.separate(output, [root, public, source, blinded])
    panel = cohort.read(root, public, source)
    other = cohort.read(root, public, blinded, all_policies, True)
    if panel.refs != other.refs or panel.prior != other.prior:
        raise ValueError("Different starting panels")
    config = {
        "original": panel.ledger["artifact_sha256"],
        "renamed": other.ledger["artifact_sha256"],
        "all": all_policies,
    }
    with _lock(output):
        code = {
            "audit": detached._digest(Path(__file__)),
            "reader": detached._digest(Path(cohort.__file__)),
        }
        pin = locks.pin(output, config, code)
        jobs = {k: (panel, other, k, output, pin) for k in panel.refs}
        result = execute(_verify, jobs, workers)
        return sealed_write(
            output / "results.json", {"plan": pin, **config, "tasks": result}
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("root", "public", "source", "blinded", "output"):
        cli.add_argument("--" + argument, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--all-policies", action="store_true")
    result = compare(**vars(cli.parse_args()))
    print(result["artifact_sha256"])
