"""Training-only interventions on any verified affine target-driven filter.

Holding the state constant or replacing its output by the current driver tests
the fitted field. Neither is a new fit or a test of physiological necessity.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import casadi as ca
import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, review
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks

from . import explain, screen, train


def intervene(law, item, kind):
    """Edit a single verified state in the compiled graph before integration."""
    if kind not in {"hold", "instant"}:
        raise ValueError("Unregistered change")
    j = law.levels.index(item["hidden"])
    i = law.targets.index(item["driver"])
    symbols = [
        ca.SX.sym(k, law.core.size1_in(t)) for t, k in enumerate(("x", "u", "p", "e"))
    ]
    x = symbols[0]
    d = law.core(*symbols)[1][i]
    if j >= x.numel() or ca.depends_on(d, x[j]):
        raise ValueError("Driver must be available independently of the hidden level")
    if kind == "instant":
        # For z = center + scale*m, use m=(d-center)/scale everywhere.
        # The independent data are absent. d comes from the simulated system.
        xx = ca.SX(x)
        xx[j] = (d - item["origin"]) / item["scale"]
        f, y, levels = law.core(xx, *symbols[1:])
    else:
        f, y, levels = law.core(*symbols)
    f[j] = 0.0
    return replace(law, core=ca.Function("clamped", symbols, [f, y, levels]))


def measure(study, law, model, parts):
    try:
        coarse = numeric.Engine(law, parts // 2)()
        fine = numeric.Engine(law, parts)()
        gap = float(np.max(np.abs((fine.y - coarse.y) / study.sd)))
        if not np.isfinite(gap) or gap > 1e-5:
            raise ArithmeticError("Unstable grid")
        warnings = sorted(
            {
                w
                for v in (fine, coarse)
                for w in review.domains(study.record, study.team, model, v)
            }
        )
        curves = review.split(study.rows, law.targets, fine.y)
        stats = study.scores(curves)
        return {
            "nmse": stats["nmse"],
            "per_target": stats["per_target"],
            "gap": gap,
            "warnings": warnings,
        }
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"nmse": None, "per_target": {}, "warnings": [str(exc)]}


def task(name, info, task):
    study, _proof, model, grid, nominal, _audit = train.base(name, info, task)
    events = [inputs(r) for r in study.rows]
    law = numeric.bundle(study.team, model)
    parts = grid["fine"]
    base = measure(study, law, model, parts)
    if base["nmse"] is None or not np.isclose(
        base["nmse"], nominal["report"]["nmse"], rtol=1e-10, atol=1e-12
    ):
        raise ArithmeticError("Different nominal forecast")
    links = screen.existing(study.record, law, numeric.Engine(law, parts)(), events)
    states = explain.memories(study.team, model, events, links)
    scopes = {}
    for item in states:
        h = item["hidden"]
        if h not in scopes:
            scopes[h] = {
                k: measure(study, intervene(law, item, k), model, parts)
                for k in ("hold", "instant")
            }
    return {"original": base, "states": states, "changes": scopes}


def one(out: Path, name: str, info: dict, item: dict, plan: str):
    path = out / name
    with _lock(path):
        key = content_hash([name, plan, item["binding"][ids.DIGEST]])
        value = locks.stage(path, "diagnostic", key, lambda: task(name, info, item))
        print(name, len(value["changes"]), flush=True)
        return content_hash({"plan": key, "value": value})


def sources():
    return {
        "training": train.sources(),
        "diagnostic": ids.sha(Path(__file__)),
        "transfer": ids.sha(Path(explain.__file__)),
    }


def run(root, docs, workers):
    method = design.method()
    tasks = train.cohort(method, docs)
    refs = design.roster(design.ROOT, method)
    out = root / "probe"
    with _lock(out):
        source = sources()
        plan = ids.write(
            out / "plan.json",
            {"method": method[ids.DIGEST], "tasks": list(tasks), "codes": source},
        )[ids.DIGEST]
        seals = execute(
            one, {n: (out, n, refs[n], t, plan) for n, t in tasks.items()}, workers
        )
        if sources() != source:
            raise ValueError("Different probe code")
        return ids.write(out / "sealed.json", {"plan": plan, "cases": seals})


def read(root, method, tasks, expected):
    head = ids.read(root / "sealed.json", expected)
    config = ids.read(root / "plan.json", head["plan"])
    if (
        config["codes"] != sources()
        or config["method"] != method[ids.DIGEST]
        or config["tasks"] != sorted(tasks)
        or set(tasks) != set(head["cases"])
    ):
        raise ValueError("Changed roster or diagnostic code")
    data = {}
    for name, identity in head["cases"].items():
        case = ids.read(root / name / "diagnostic.json", identity)
        if case["plan"] != content_hash(
            [name, head["plan"], method["tasks"][name]["binding"][ids.DIGEST]]
        ):
            raise ValueError("Different source graph")
        data[name] = case["value"]
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("docs", nargs="+", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    print(run(a.root, a.docs, a.workers)[ids.DIGEST])
