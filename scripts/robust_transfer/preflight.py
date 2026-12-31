"""Read-only structural checks for a raw differential graph and its fitted rates.

Neither diagnostic is a new selection rule. The history bound needs no
coefficient estimate. The sign argument assumes existence and uniqueness of
a finite solution and uses all real-valued external inputs unless restricted.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import fsum
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import training
from scripts.protected_functions import diagnosis

from . import models


def history(t: training.Training, raw: dict) -> dict:
    """Project the measured training outputs before fitting a single coefficient."""
    by_target = models.floor(t, raw)
    edges = models.restore(t.brief, raw).edges
    missing = []
    for target in t.brief.y:
        connected = diagnosis.ancestors(edges, target)
        for source in t.brief.u:
            if source in connected or t.brief.keys[source] in t.rows[0]["covariates"]:
                continue
            inputs = tuple(v for v in t.brief.u if v != source)
            conditional = diagnosis._floor(t, target, inputs)
            if conditional["bound"] > by_target[target] + 1e-11:
                raise ArithmeticError("Inconsistent conditional histories")
            missing.append({"source": source, "target": target, **conditional})
    return {
        "bound": fsum(by_target.values()),
        "by_target": by_target,
        "conditional": missing,
        "roles": t.brief.keys,
    }


def obstruction(
    flow: graph.Flow, gain: float, receiver: str, positive: set[str]
) -> str | None:
    """Return a reason when this term cannot certify an inward boundary sign."""
    for end in flow.effects:
        if end[1:] == receiver:
            break
    else:
        return None
    if gain == 0:
        return None
    if flow.factors:
        name, *factors = flow.factors
        if receiver in factors or (receiver == name and flow.shape != "inhibit"):
            return None
        if flow.shape == "sin":
            return "periodic_factor"
        if flow.shape in ("level", "sat", "log", "tanh"):
            factors.append(name)
        elif flow.shape not in ("hill", "inhibit"):
            raise ValueError("Unknown signed shape")
        if any(n not in positive and k % 2 for n, k in Counter(factors).items()):
            return "unrestricted_factor"
    if (end[0] == "+") != (gain > 0):
        return "negative_multiplier"
    return None


def inward(model, theta, starts, required, *, extra=None, inputs=()):
    """Fixed point of sufficient simultaneous inward conditions.

    'starts' contains only states whose initial nonnegativity is guaranteed.
    A state surviving the elimination can depend on another survivor. This
    tests the whole face for each survivor with all others nonnegative.
    """
    keep = set(starts)
    if not set(required) <= keep:
        raise ValueError("Bad initial state for sign guarantee")
    gaps = {}
    while True:
        failed = {}
        for state in sorted(keep):
            findings = []
            for i, f in enumerate(model.flows):
                reason = obstruction(f, theta[i], state, keep | set(inputs))
                if reason:
                    findings.append({"flow": i, "reason": reason})
            if extra == state:
                findings.append({"flow": None, "reason": "added_expression"})
            if findings:
                failed[state] = findings
        if not failed:
            break
        keep.difference_update(failed)
        gaps.update(failed)
    status = (
        "no_constraint"
        if not required
        else "sufficient"
        if set(required) <= keep
        else "unresolved"
    )
    return {
        "status": status,
        "constrained": sorted(required),
        "invariant_subset": sorted(keep),
        "gaps": gaps,
        "assumed_nonnegative_inputs": sorted(inputs),
    }


def signs(t, point: dict | None, *, nonnegative=()) -> dict:
    """For this fitted ODE only. A non-certificate never establishes failure."""
    if not point or "model" not in point:
        return {"status": "no_differential_model"}
    b = t.brief
    if not set(nonnegative) <= set(b.u):
        raise ValueError("Unknown supplied input")
    term = point["addition"]
    f = models.build(b, point["model"], term)
    theta = models.allowed(t, f, point["result"]["theta"], term is not None)
    constrained = {y for y in b.y if b.task.domains[b.keys[y]] == "nonnegative"}
    hidden = f.model.z
    starts = set(constrained)
    for index, (z, kind) in enumerate(
        zip(hidden, f.model.hidden, strict=True), len(b.y)
    ):
        if kind == "stock":
            constrained.add(z)
        if kind == "zero" or theta[f.initials[index]] >= 0:
            starts.add(z)
    return inward(
        f.model,
        theta,
        starts,
        constrained,
        extra=term["target"] if term else None,
        inputs=nonnegative,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("packet", type=Path)
    parser.add_argument(
        "graph", type=Path, help="Strict JSON with hidden and flows only"
    )
    parser.add_argument("dest", type=Path)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    if a.dest.resolve().is_relative_to(a.packet.resolve()):
        raise ValueError("Keep the public packet unchanged")
    t = training.receive(a.packet)
    result = history(t, p.read(a.graph))
    record = {
        "source": ids.sha(Path(__file__)),
        "graph": ids.sha(a.graph),
        "training": {f.name: ids.sha(f) for f in a.packet.iterdir()},
        "history": result,
    }
    tag = p.save(a.dest, record, verify=a.verify)
    print(json.dumps({"diagnostic": tag, "bound": result["bound"]}, sort_keys=True))


if __name__ == "__main__":
    main()
