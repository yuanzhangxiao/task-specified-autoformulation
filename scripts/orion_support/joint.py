"""Fit a supplied support from its own authenticated, zero-extended parent."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_family import edits, optimize, search, train
from scripts.graph_release import locks, release
from scripts.orion_grouped import cold
from scripts.orion_single import train as single

CAP = 720
ARMS = ("clean", "hindsight")


def identity():
    return {
        "training": train.identity(),
        "parents": single.identity(),
        "solver": content_hash(Path(__file__).read_text()),
        "package": content_hash(Path(__file__).with_name("__init__.py").read_text()),
    }


def terms_only(path: Path) -> tuple[str, ...]:
    """The sole full-data access. Consume no model, score or parameter values."""
    return support(sealed_read(path)["choice"]["selected"]["terms"])


def support(terms):
    if not isinstance(terms, list) or not all(isinstance(k, str) for k in terms):
        raise ValueError("Expected ordered term names")
    names = tuple(terms)
    edits.validate(names)
    return names


def sources(a):
    """Authenticate each 15-event base, search receipt and subset term list."""
    cold.separate(a.root, [a.public, a.prior, a.parents, a.hypothesis])
    fixed = terms_only(a.hypothesis)
    text, rows = release.packet(a.public)
    schema = train.configuration(text, rows, "singles")
    pin = cold.check_plan(a.prior, schema, train.identity())
    receipt = sealed_read(a.prior / "training.json")
    if (
        receipt["plan"] != pin
        or receipt["results"].keys() != schema["assign"].keys()
        or receipt["training_only"] is not True
    ):
        raise ValueError("Altered broad training panel")
    _, work, originals = single.read(a.public, a.parents)
    jobs, history, bindings = {}, {}, {}
    for tag, (key,) in schema["assign"].items():
        path = a.prior / tag
        item = sealed_read(path / "parent.json")
        subset = work[key]
        evidence = receipt["results"][tag]
        if (
            item["public"] != content_hash([text, subset])
            or item["artifact_sha256"] != evidence["parent"]
            or item["parent"] != originals[key]
        ):
            raise ValueError("Different observations, v4 parent or preparation")
        parent = item["parent"]["model"]
        earlier = search.result(path / "broad", item["public"], parent, "broad")
        if earlier["artifact_sha256"] != evidence["broad"]:
            raise ValueError("Different historical support")
        local = support(earlier["choice"]["selected"]["terms"])
        terms = {"clean": local, "hindsight": fixed}
        jobs[tag] = (subset, parent, terms)
        history[tag] = earlier["choice"]["selected"]
        bindings[tag] = {
            "omitted": key,
            "public": item["public"],
            "parent": item["artifact_sha256"],
            "broad": evidence["broad"],
            "terms": terms,
        }
    return {"assign": bindings, "cap": CAP, "route": "diagnostic_only"}, jobs, history


def initial(base, terms):
    """One physical parent, with every new coefficient identically zero."""
    edits.validate(terms)
    p = np.asarray(base, dtype=float)
    if p.shape != (edits.N,) or not np.isfinite(p).all():
        raise ValueError("Expected the unexpanded parameter vector")
    return np.r_[p, np.zeros(len(terms))]


def solve(rows, parent, terms):
    """Same solve in each arm. Neither the assignment ID nor arm is a feature."""
    data, locked, p = optimize.basis(rows, parent)
    point = initial(p, terms)
    try:
        return optimize.Panel(data).fit(terms, point, locked, cap=CAP)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        return {
            "point": None,
            "terms": list(terms),
            "start": point.tolist(),
            "calls": None,
            "cap": CAP,
            "audit": {"failure": str(error)},
        }


def _worker(root, key, rows, parent, terms):
    started = perf_counter()
    with _lock(root):
        result = locks.stage(root, "trial", key, lambda: solve(rows, parent, terms))
        print(
            root.parent.name,
            root.name,
            len(terms),
            result["calls"],
            result["audit"].get("training_nmse", result["audit"].get("failure")),
            round(perf_counter() - started, 2),
            flush=True,
        )
        return content_hash(result)


def check_trial(item, base, terms, locked):
    """Reject any changed starts, support, budget or measured-start decay."""
    if (
        item["start"] != initial(base, terms).tolist()
        or item["terms"] != list(terms)
        or item["cap"] != CAP
        or (item["calls"] is not None and not 1 <= item["calls"] <= CAP)
    ):
        raise ValueError("Different training problem")
    if item["point"] is None:
        if "failure" not in item["audit"]:
            raise ValueError("Missing fit without failure reason")
        return
    p = np.array(item["point"])
    lo, hi = edits.bounds(terms)
    if (
        p.shape != lo.shape
        or not np.all((lo <= p) & (p <= hi))
        or (locked and p[1] != base[1])
        or item["calls"] is None
    ):
        raise ValueError("Invalid fitted point")


def rebuild(root, stamp, jobs):
    records = {}
    trials = {}
    for tag, (rows, parent, terms) in jobs.items():
        _, locked, base = optimize.basis(rows, parent)
        trials[tag] = {}
        records[tag] = {}
        for arm in ARMS:
            saved = sealed_read(root / tag / arm / "trial.json")
            if saved["plan"] != content_hash([stamp, tag, arm]):
                raise ValueError("Different assignment")
            item = saved["value"]
            check_trial(item, base, terms[arm], locked)
            records[tag][arm] = content_hash(item)
            trials[tag][arm] = item
        if (
            terms["clean"] == terms["hindsight"]
            and trials[tag]["clean"] != trials[tag]["hindsight"]
        ):
            raise ValueError("Identical supports should reproduce identical fits")
    return {"plan": stamp, "records": records}, trials


def run(a):
    schema, jobs, _ = sources(a)
    with _lock(a.root):
        start = identity()
        stamp = locks.pin(a.root, schema, start)
        print("Joint plan", stamp, flush=True)
        requests = {
            (tag, arm): (
                a.root / tag / arm,
                content_hash([stamp, tag, arm]),
                rows,
                parent,
                terms[arm],
            )
            for tag, (rows, parent, terms) in jobs.items()
            for arm in ARMS
        }
        results = train.execute(_worker, requests, a.workers)
        receipt, _ = rebuild(a.root, stamp, jobs)
        if (
            any(receipt["records"][k][arm] != v for (k, arm), v in results.items())
            or start != identity()
        ):
            raise ValueError("Trial receipt or implementation changed")
        return sealed_write(a.root / "decisions.json", receipt)


def read(a):
    schema, jobs, history = sources(a)
    stamp = cold.check_plan(a.root, schema, identity())
    receipt, trials = rebuild(a.root, stamp, jobs)
    seal = sealed_read(a.root / "decisions.json")
    if seal["artifact_sha256"] != content_hash(receipt):
        raise ValueError("Changed decision ledger")
    return seal["artifact_sha256"], schema["assign"], jobs, history, trials


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "parents", "prior", "hypothesis"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


if __name__ == "__main__":
    command = parser()
    command.add_argument("--workers", type=int, default=1, choices=(1, 2))
    print("decisions", run(command.parse_args())["artifact_sha256"])
