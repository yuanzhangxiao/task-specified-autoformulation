"""Check the consequence of missing rivals with fresh synthetic observations.

No measurements are assigned an invented error scale in the public experiment.
This separate simulation uses the same designs and trained predictions only.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import freeze
from scripts.graph_release import locks
from scripts.ordered_assessment.storage import array_digest, export
from scripts.pathway_assessment.public import public_code

from . import grammar, prospective, proximity, public
from .evaluation import ALPHA
from .numerics import Fold, split

NOISE = (0.1, 0.5)
POWER = 0.8
SEED = 6108432


def exercise(d: proximity.Design, *, n: int, index: int, fold: int) -> dict:
    """Only frozen predictions, labels and an artificial noise law enter here."""
    result = {
        "forecasts": {
            p.name: {
                **p.meta,
                "fails": sorted(p.fails),
                "deletion": p.deletion,
                "centered_sha256": array_digest(p.mean),
            }
            for p in d.points
        },
        "reference": d.points[0].name,
        "post_start_observations": d.points[0].mean.size,
        "separation": proximity.distances(d, ALPHA, POWER),
        "synthetic": {},
    }
    if not any(p.deletion and p.fails for p in d.points):
        result["reason"] = "No base opposition"
        return result
    g = prospective.compress(d)
    result["joint_dimension"] = int(g.directions.shape[1])
    result["indistinguishable"] = [
        [d.points[i].name for i in group] for group in g.aliases if len(group) > 1
    ]
    for j, scale in enumerate(NOISE):
        result["synthetic"][str(scale)] = prospective.experiment(
            d, g, scale, n, [SEED, index, fold, j]
        )
    return result


def study(program: grammar.Program, data: Fold, index: int, fold: int, n: int) -> dict:
    return exercise(proximity.roster(program, data), n=n, index=index, fold=fold)


def run(
    compiled: Path, method: Path, pin: str, root: Path, *, smoke: bool = False
) -> dict:
    version = freeze.load(method, pin)
    local = (
        "graph_release/causal_assess",
        "graph_release/topology",
        "graph_release/bayes",
        *(
            "pathway_assessment/" + k
            for k in ("public", "specification", "inference", "questions", "geometry")
        ),
        *(
            "competing_hypotheses/" + k
            for k in (
                "__init__",
                "activity",
                "stress",
                "proximity",
                "prospective",
                "evaluation",
                "controls",
                "public",
                "generation",
                "selection",
                "lag",
                "grammar",
                "overlap",
                "numerics",
                "process",
                "routes",
            )
        ),
    )
    cfg = {
        "method": pin,
        "name": "automatic_rivals_fixed_reference_v1",
        "smoke": smoke,
        "seed": SEED,
        "alpha": ALPHA,
        "n": 16 if smoke else 1024,
        "noise": NOISE,
        "power": POWER,
        "synthetic_measurements_only": True,
    }
    with _lock(root):
        plan = locks.pin(root, cfg, public_code(local))
        results = {}
        for i, (key, item) in enumerate(sorted(version["tasks"].items())):
            t, rows = public.packet(compiled, key, item)
            program = grammar.compile_program(t)
            results[key] = [
                locks.stage(
                    root,
                    f"design_{i:03d}_{j}",
                    plan,
                    partial(study, program, split(t, rows, j), i, j, cfg["n"]),
                )
                for j in range(2)
            ]
            if smoke:
                break
        digest = export(
            root / "results.json", {"plan": plan, "config": cfg, "designs": results}
        )
        return {
            "plan": plan,
            "digest": digest,
            "tasks": len(results),
            "synthetic": sum(
                v["expanded"]["n"]
                for pair in results.values()
                for f in pair
                for v in f["synthetic"].values()
            ),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("compiled", type=Path)
    p.add_argument("method", type=Path)
    p.add_argument("pin")
    p.add_argument("root", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    print(json.dumps(run(a.compiled, a.method, a.pin, a.root, smoke=a.smoke), indent=2))
