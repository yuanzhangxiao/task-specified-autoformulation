"""Post-hoc training-only sensitivity for candidates without an initial finite fit.

These grid checks are never eligible for selection or validation.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import system

from . import binding, certificate, refit

GRID = (1.0, 0.25, 4.0)


def diagnose(obj, law, kind: str, params: list) -> dict:
    """Show whether pure forward propagation succeeds, without derivatives."""
    point = dyn.point(law, params)
    probes = {}
    for parts in sorted({max(2, obj.parts // 2), obj.parts, min(64, 2 * obj.parts)}):
        try:
            y = numeric.Engine(point, parts)().y
            scale = [obj.scales[n] for n in law.targets]
            amp = float(np.max(np.abs(y / scale)))
            probes[str(parts)] = amp if math.isfinite(amp) else None
        except ArithmeticError:
            probes[str(parts)] = None
    try:
        run = system.simulate(obj, law, kind, params)
    except ValueError as err:
        if str(err) != "Invalid integration resolution" or obj.parts != 64:
            raise
        run = {"curves": None, "warnings": ["grid limit"]}
    return {
        "params": params,
        "max_abs_sd": probes,
        "finite": bool(run["curves"]),
        "warnings": run["warnings"],
    }


def one(
    parent: Path, folder: Path, route: dict, task: dict, items: dict, pin: str
) -> dict:
    text, rows = release.packet(design.ROOT / "compiled" / route["case"])
    if content_hash([text, rows]) != task["binding"]["public"]:
        raise ValueError("Changed training packet")
    obj = system.bind(parent, route, task, [inputs(row) for row in rows])
    cal = dyn.scale(obj.law, obj.item, rows)
    out = {}
    with _lock(folder):
        for k, spec in items.items():
            family = certificate.compile_family(spec)
            law = binding.construct(obj.law, obj.item, obj.events, cal, family)
            kind = "serial" if family.stages == 2 else "single"
            values = []
            for i, (g, t) in enumerate(itertools.product(GRID, repeat=2)):
                params = [math.log(g), math.log(t)]
                value = locks.stage(
                    folder,
                    f"{k}-{i}",
                    content_hash([pin, spec, params]),
                    lambda v=params, op=law, h=kind: diagnose(obj, op, h, v),
                )
                values.append(value)
            out[k] = values
    return out


def run(folder: Path, prev: Path, parent: Path, ref: str, workers: int) -> str:
    _, method, links, _, _, laws, new = refit.load(folder, prev, ref)
    plan = {"fit": ref, "source": ids.sha(Path(__file__)), "selection": False}
    tasks = {}
    for k, link in links.items():
        items = {
            n: laws[k][n]
            for n, r in new[k].items()
            if r["optimum"] and r["optimum"]["fit_nmse"] is None
        }
        if items:
            tasks[k] = (
                parent,
                folder / "sensitivity" / plan["source"] / k,
                link,
                method["tasks"][link["case"]],
                items,
                content_hash([plan, k]),
            )
    result = execute(one, tasks, workers)
    with _lock(folder):
        return ids.write(folder / "sensitivity.json", plan | {"check": result})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("fit")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(run(a.folder, a.previous, a.parent, a.fit, a.workers))
