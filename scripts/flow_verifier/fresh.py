"""Exercise the public verifier on the decisions without using prior effect scores.

This is an interface test on already fitted equations. It never proposes or
fits a model. Only after computing each result do we compare it to the replay.
Use the same simultaneous error allowance as the full study.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import audit, corpus, engine, verify


def slate(pool: dict) -> list[str]:
    """Every primary, separate endorsement and provisional scientific lead."""
    s = pool["selection"]["complete"]
    keys = {
        c["key"]
        for c in (s["primary"], s["scientific"], s["scientific_first"]["choice"])
        if c
    }
    if not keys or any(not pool["models"][k]["eligible"] for k in keys):
        raise ValueError("Empty or ineligible slate")
    return sorted(keys)


def marks(rows: list) -> list:
    return [
        [
            c.get(k)
            for k in ("citation", "kind", "source", "target", "actor", "role", "status")
        ]
        for c in rows
    ]


def compare(t, spec, law, models, calibration, recorded) -> dict:
    """Create fresh evidence for the same bound claim and calibrated experiment."""
    ctx = engine.context(t, spec, law)
    full = verify.Context.build(
        t, ctx.program, law, calibration["level_q"], calibration["pair_q"]
    )
    found = {}
    for name, trial in sorted(models.items()):
        hard, opt, _, _ = engine.assess_one(t, trial, full)
        found[name] = {"checks": marks(hard), "optional": marks(opt)}
    if set(found) != set(recorded):
        raise ValueError("Unpaired interface test")
    return {
        name: {
            "kind": next(
                k for k in ("model", "readout") if k in models[name]["option"]
            ),
            "fresh": row,
            "same": all(v == marks(recorded[name][k]) for k, v in row.items()),
        }
        for name, row in found.items()
    }


def evaluate(args):
    j, root, calibration, pool, stamp, folder, repeat = args
    keys = slate(pool)
    if set(keys) - j.fits.keys():
        raise ValueError("Need a typed source model")
    key = ids.content_hash([stamp, j.parent(stamp), keys])

    def compute():
        t, _, law = j.public(root)
        return compare(
            t,
            j.spec,
            law,
            {k: j.fits[k] for k in keys},
            calibration,
            {k: pool["models"][k] for k in keys},
        )

    path = folder / (j.name + ".json")
    if repeat:
        ids.read(path, ids.content_hash({"plan": key, "value": compute()}))
    else:
        locks.stage(folder, j.name, key, compute)
    return j.name, ids.sha(path)


def method(receipt):
    return {
        "assessment": receipt,
        "sources": ids.sha(Path(__file__)),
        "engine": ids.content_hash(audit.method()),
    }


def run(base: Path, dest: Path, receipt: str, workers: int = 2, *, repeat=False):
    config, pools, _charts, _controls = audit.load(dest, receipt)
    inputs = corpus.Inputs.load(base)
    if pools.keys() != inputs.jobs.keys() or workers < 1:
        raise ValueError("Invalid interface roster or worker count")
    folder = dest / "interface"
    with _lock(folder):
        stamp = ids.write(folder / "method.json", method(receipt))[ids.DIGEST]
        args = [
            (
                j,
                inputs.source.root,
                config["calibration"],
                pools[k],
                stamp,
                folder / "pools",
                repeat,
            )
            for k, j in sorted(inputs.jobs.items(), reverse=repeat)
        ]
        index = {}
        with ProcessPoolExecutor(max_workers=workers) as p:
            for k, digest in p.map(evaluate, args):
                index[k] = digest
                print(len(index), len(args), k, flush=True)
        if stamp != ids.content_hash(method(receipt)) or index.keys() != pools.keys():
            raise ValueError("Different implementation or job list")
        result = ids.write(folder / "index.json", {"method": stamp, "jobs": index})[
            ids.DIGEST
        ]
        if repeat:
            ids.write(folder / "repeat.json", {"index": result})
        return result


def load(dest: Path, receipt: str, tag: str, pools: dict):
    root = dest / "interface"
    idx = ids.read(root / "index.json", tag)
    ids.read(root / "repeat.json", ids.content_hash({"index": tag}))
    ids.read(root / "method.json", idx["method"])
    if (
        idx["method"] != ids.content_hash(method(receipt))
        or idx["jobs"].keys() != pools.keys()
    ):
        raise ValueError("Changed set of decisions")
    result = {}
    for key, digest in idx["jobs"].items():
        path = root / "pools" / (key + ".json")
        if ids.sha(path) != digest:
            raise ValueError("Changed verification")
        item = sealed_read(path)["value"]
        if sorted(item) != slate(pools[key]):
            raise ValueError("Missing decision")
        result[key] = item
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("receipt")
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--verify", dest="repeat", action="store_true")
    print(run(**vars(cli.parse_args())))
