"""Replay shared Gaussian draws through the three nested rival comparisons."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import export
from scripts.pathway_assessment.public import public_code

from . import controls, evaluation

SEED = 4826531


def simulate(controlled: bool, measured: bool, n: int, prior: int) -> dict:
    c = controls.design(controlled=controlled, measured=measured)
    streams = np.random.SeedSequence([SEED, int(controlled), int(measured)]).spawn(2)
    noise = np.random.default_rng(streams[0]).standard_normal((n, len(c.bank[0].mu)))
    # The same realization of measurement error is used across alternatives.
    fixed = {}
    for i, b in enumerate(c.bank):
        fixed[b.name] = evaluation.evaluate(
            c, b.mu + b.loadings.sum(axis=1) + noise, np.full(n, i)
        )
    rng = np.random.default_rng(streams[1])
    p = evaluation.weights(c, evaluation.panels(c)["complete"])
    ids = rng.choice(len(p), size=prior, p=p / p.sum())
    observations = rng.standard_normal((prior, noise.shape[1]))
    for i, b in enumerate(c.bank):
        select = ids == i
        coefs = rng.standard_normal((int(select.sum()), b.loadings.shape[1]))
        observations[select] += b.mu + coefs @ b.loadings.T
    return {
        "models": {
            m.key: {
                "choices": m.choice,
                "failed": sorted(m.fails),
                "edges": sorted(m.graph.edges),
            }
            for m in c.roster
        },
        "fixed": fixed,
        "prior": evaluation.evaluate(c, observations, ids),
    }


def run(root: Path, *, smoke: bool = False) -> dict:
    cfg = {
        "name": "rival_simulation_v1",
        "smoke": smoke,
        "seed": SEED,
        "alpha": evaluation.ALPHA,
        "n": 12 if smoke else 1024,
        "prior": 32 if smoke else 8192,
    }
    paths = (
        "graph_release/topology",
        "graph_release/bayes",
        *(
            "pathway_assessment/" + n
            for n in (
                "__init__",
                "inference",
                "geometry",
                "specification",
                "questions",
                "public",
            )
        ),
        *(
            "competing_hypotheses/" + n
            for n in (
                "__init__",
                "generation",
                "lag",
                "controls",
                "evaluation",
                "simulation",
            )
        ),
    )
    with _lock(root):
        seal = locks.pin(root, cfg, public_code(paths))
        results = {}
        for controlled in (False, True):
            for measured in (False, True):
                name = ("controlled" if controlled else "ordinary") + (
                    "_measured" if measured else "_hidden"
                )
                results[name] = locks.stage(
                    root,
                    name,
                    seal,
                    partial(simulate, controlled, measured, cfg["n"], cfg["prior"]),
                )
        digest = export(
            root / "results.json", {"plan": seal, "config": cfg, "panels": results}
        )
        return {"plan": seal, "digest": digest, "panels": len(results)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    print(json.dumps(run(a.root, smoke=a.smoke), indent=2))
