"""Score blinded controls using role-only predicates, then join their labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import audit, graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import actors, features, language, process

CONTROLS = "a6c4be5b9adac6442ee50fcc909963d91b4b439ba1a99faaf57f2c97213430a9"


def polynomial(test: dict) -> tuple[actors.Realization, language.Claim]:
    """The control contract specifies positive interior products.

    Combine identical monomials before determining signs. Never use a sampled
    sign to resolve a sum of opposing monomials with different powers.
    """
    ids.exact(test, {"inputs", "targets", "hidden", "flows", "claim"})
    u, y, h = (tuple(test[k]) for k in ("inputs", "targets", "hidden"))
    if not set(h) <= set(graph.STARTS):
        raise ValueError("Unknown hidden domain")
    q = language.Claim.read(test["claim"], u, y)
    flows, gains = [], []
    for item in test["flows"]:
        ids.exact(item, {"effects", "factors", "gain"})
        if not features.number(item["gain"]) or item["gain"] <= 0:
            raise ValueError("Unknown control gain")
        gains.append(item["gain"])
        flows.append(
            graph.Flow(tuple(item["effects"]), "level", tuple(item["factors"]))
        )
    m = graph.Model(h, tuple(flows))
    coords = (*u, *y, *m.z)
    if len(set(coords)) != len(coords) or any(
        not set(f.factors) <= set(coords)
        or not {e[1:] for e in f.effects} <= set(y) | set(m.z)
        for f in m.flows
    ):
        raise ValueError("Unbound factor or state")
    safe = set(u) | set(y) | {z for z, k in zip(m.z, h, strict=True) if k == "stock"}
    terms = defaultdict(lambda: defaultdict(float))
    for f, g in zip(m.flows, gains, strict=True):
        for e in f.effects:
            for i, s in enumerate(f.factors):
                power = tuple(sorted(f.factors[:i] + f.factors[i + 1 :]))
                terms[s, e[1:]][power] += g if e[0] == "+" else -g
    live, samples = {}, {}
    for edge, rates in terms.items():
        signs = {np.sign(v) for v in rates.values() if v}
        if signs:
            live[edge] = "+" if signs == {1} else "-" if signs == {-1} else "mixed"
        samples[edge] = np.array(
            [sum(g * x ** len(p) for p, g in rates.items()) for x in (1.0, 2.0)]
        )
    p = audit.Profile(m.z, m.edges, live, None, [])
    points = {k: np.array([1.0, 2.0]) for k in coords}
    a = actors.Activity(points, samples)
    return actors.Realization(p, y, m, tuple(gains), frozenset(safe), a), q


def predict(test: dict) -> tuple[str, dict]:
    """This function has no access to IDs, labels or explanatory prose."""
    if "claim" not in test:
        ids.exact(test, {"time", "departure", "radius", "feature", "lower", "upper"})
        b = features.Bound(test["feature"], test["lower"], test["upper"])
        s = features.bounds(test["time"], test["departure"], test["radius"])
        return b.feature, s.test(b)
    r, q = polynomial(test)
    if q.role != "required":
        raise ValueError("These analytic controls require positive assertions")
    tests = {
        **dict.fromkeys(language.CHAINS, actors.via),
        "exclusive_production": process.exclusive,
        "common_loss": process.common_loss,
        "accumulated_opposition": actors.opposition,
    }
    return q.kind, tests[q.kind](r, q)


def score(source: Path, dest: Path) -> dict:
    with _lock(dest):
        return _score(source, dest)


def _score(source: Path, dest: Path) -> dict:
    if source.is_symlink() or ids.sha(source) != CONTROLS:
        raise ValueError("Unrecognized control file")
    obj = json.loads(source.read_bytes())
    cases = obj["cases"]
    if obj["version"] != 1 or len({e["id"] for e in cases}) != len(cases):
        raise ValueError("Mismatched controls")
    stamp = ids.content_hash(
        {
            "supplied": CONTROLS,
            "code": [
                ids.sha(Path(k.__file__)) for k in (actors, process, language, features)
            ]
            + [ids.sha(Path(__file__))],
        }
    )
    outputs = []
    for case in cases:
        test = case["test"]
        pin = ids.content_hash([stamp, test])
        res = locks.stage(dest, pin, stamp, lambda t=test: locks.plain(predict(t)))
        outputs.append(res)
    summary = []
    for c, (kind, pred) in zip(cases, outputs, strict=True):
        summary.append(
            {
                "id": c["id"],
                "kind": kind,
                "expected": c["expected"],
                "result": pred,
                "match": c["expected"] == pred["status"],
            }
        )
    return ids.write(dest / "index.json", {"method": stamp, "results": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    scored = score(**vars(p.parse_args()))
    print(scored[ids.DIGEST])
    print(len(scored["results"]), "controls")
    for row in scored["results"]:
        if not row["match"]:
            print(row)
