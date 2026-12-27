"""Offline charts joined to the immutable decisions after model selection."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import equations
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.independent_verifier import figures
from scripts.process_evidence import review

from . import audit, corpus, fresh

ASSESSMENT = "056a133583ed850fac6523b0c88a543bf896d81f8764d5615304f30e1eaeba4b"
SENSITIVITY = "a581232cbfe29b9017f3de4c751bdef1cc815606f20d0a432bfc4c0530024f8d"


def render_one(s, job, slots):
    """Store complete training curves for the selected models of every pool."""
    t, _, _ = job.public(s.root)
    if job.curves:
        data = figures.pool(s, job.code)
        eq = {k: s.catalog[job.code][k] for k in slots}
    else:
        data = figures.schedules(t)
        data["predicted"] = {
            k: figures.packed(figures.fitted(t, job.fits[k])) for k in slots
        }
        eq = {k: review.render(t.brief, t.data.info, job.fits[k]) for k in slots}
    if set(slots) != data["predicted"].keys() or any(
        not item["equations"] for item in eq.values()
    ):
        raise ValueError("Wrong display membership")
    data["equations"] = eq
    return {"series": figures.payload(locks.plain(data))}


def collect(root: Path, base: Path, *, repeat=False):
    _, pools, _, _ = audit.load(root, ASSESSMENT)
    inputs = corpus.Inputs.load(base)
    plans = descriptor()
    folder = root / "display"
    with _lock(folder):
        tag = ids.write(folder / "method.json", plans)[ids.DIGEST]
        jobs = {}
        for key, j in sorted(inputs.jobs.items(), reverse=repeat):
            name = folder / "curves" / (key + ".json")
            slots = (
                sorted(pools[key]["models"]) if j.curves else fresh.slate(pools[key])
            )
            stamp = ids.content_hash([j.parent(tag), slots])

            def make(job=j, names=slots):
                return render_one(inputs.source, job, names)

            if repeat:
                ids.read(name, ids.content_hash({"plan": stamp, "value": make()}))
            else:
                locks.stage(name.parent, key, stamp, make)
            jobs[key] = ids.sha(name)
            if len(jobs) % 10 == 0:
                print(len(jobs), len(inputs.jobs), flush=True)
        if jobs.keys() != pools.keys() or descriptor() != plans:
            raise ValueError("Incomplete plot roster")
        result = ids.write(folder / "index.json", {"plan": tag, "jobs": jobs})[
            ids.DIGEST
        ]
        if repeat:
            ids.write(folder / "repeat.json", {"index": result})
    return result


def descriptor() -> dict:
    return {
        "receipts": [ASSESSMENT, SENSITIVITY],
        "implementation": [
            ids.sha(Path(f))
            for f in [
                __file__,
                figures.__file__,
                review.__file__,
                equations.__file__,
                fresh.__file__,
            ]
        ],
    }


def load(root: Path, tag: str, keys):
    from autoformalism.rebuttal.prefit_replay import sealed_read

    folder = root / "display"
    obj = ids.read(folder / "index.json", tag)
    ids.read(folder / "repeat.json", ids.content_hash({"index": tag}))
    if obj["plan"] != ids.content_hash(descriptor()) or obj["jobs"].keys() != set(keys):
        raise ValueError("Changed plot coverage")
    ids.read(folder / "method.json", obj["plan"])
    out = {}
    for key, signature in obj["jobs"].items():
        path = folder / "curves" / (key + ".json")
        if ids.sha(path) != signature:
            raise ValueError("Modified plot")
        out[key] = sealed_read(path)["value"]["series"]
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("--verify", action="store_true", dest="repeat")
    print(collect(**vars(cli.parse_args())))
