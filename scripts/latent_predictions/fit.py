"""Same two log-parameter optimization on each candidate. No validation reader."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.public_fitting import _lock, _runtime
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, placement, review
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_hybrid import explain, graph
from scripts.shape_screen import flow

from . import dynamics as dyn
from . import stage, system

BUDGET = 36


def code():
    return {
        "implementation": ids.sha(Path(__file__)),
        "modules": [
            ids.sha(Path(m.__file__))
            for m in (dyn, system, explain, graph, numeric, placement, review, flow)
        ],
        "runtime": _runtime(),
    }


def objective(law, parts, rows, scales):
    """Mean of post-initial normalized MSEs over events and outputs."""
    if any(
        r.get("split", "train") != "train"
        or r["trajectory_id"].startswith(("val_", "validation_", "test_"))
        for r in rows
    ):
        raise ValueError("Expected training observations")
    sd = np.array([scales[k] for k in law.targets])
    truth = np.vstack(
        [np.column_stack([r["targets"][k] for k in law.targets]) for r in rows]
    )
    weights = placement._layout(rows, law, sd, [])[0] / math.sqrt(len(rows))
    if weights.shape != truth.shape or np.any(sd <= 0) or not np.isfinite(truth).all():
        raise ValueError("Bad alignment or scale")
    engine = numeric.Engine(law, parts, law.free, np.full(2, dyn.LIMIT))
    return engine, truth, weights


def optimize(law, parts, rows, scales):
    engine, truth, weights = objective(law, parts, rows, scales)
    best = math.inf
    chosen = np.zeros(2)
    previous = None
    result = None
    losses = []

    def evaluate(z):
        nonlocal previous, result, best, chosen
        if previous is None or not np.array_equal(z, previous):
            y, jac = engine(z)
            r = ((y - truth) * weights).ravel()
            g = (jac * weights[:, :, None]).reshape(-1, 2)
            loss = float(r @ r)
            if not (math.isfinite(loss) and np.isfinite(g).all()):
                raise ArithmeticError("Optimizer overflow")
            if loss < best:
                best = loss
                chosen = z.copy()
            losses.append(loss)
            result = (r, g)
            previous = z.copy()
        return result

    try:
        out = least_squares(
            lambda v: evaluate(v)[0],
            np.zeros(2),
            jac=lambda v: evaluate(v)[1],
            bounds=(-1.0, 1.0),
            x_scale="jac",
            gtol=1e-11,
            max_nfev=BUDGET,
        )
        status = int(out.status)
    except (ArithmeticError, np.linalg.LinAlgError):
        status = -1
    if engine.calls > BUDGET:
        raise ValueError("Fit budget exceeded")
    return {
        "params": (dyn.LIMIT * chosen).tolist(),
        "fit_parts": parts,
        "max_evaluations": BUDGET,
        "status": status,
        "calls": engine.calls,
        "extra_integrations": engine.forward.calls if engine.forward else 0,
        "at_boundary": bool(max(abs(chosen)) >= 1 - 1e-5),
        "losses": losses,
        "fit_nmse": best if math.isfinite(best) else None,
    }


def one(parent, folder, key, task, route, pin):
    name = route["case"]
    base = content_hash([pin, key, route])
    dest = folder / key
    with _lock(dest):
        if (dest / "receipt.json").exists():
            return read_trial(dest, base)[0]
        text, rows = release.packet(design.ROOT / "compiled" / name)
        if content_hash([text, rows]) != task["binding"]["public"]:
            raise ValueError("Changed training packet")
        obj = system.bind(parent, route, task, [inputs(r) for r in rows])
        cal = dyn.scale(obj.law, obj.item, rows)
        data = {}
        for k in dyn.FAMILIES:

            def run(kind=k):
                law = obj.hypothesis(cal, kind)
                optimum = (
                    optimize(law, max(2, obj.parts // 2), rows, obj.scales)
                    if kind != "rescaled"
                    else None
                )
                params = (optimum or data["single"]["optimum"])["params"]
                old = system.simulate(obj, law, kind, [0.0, 0.0])
                updated = system.simulate(obj, law, kind, params)
                if kind == "single":
                    orig = numeric.Engine(obj.law, obj.parts)().y
                    recalculated = numeric.Engine(law, obj.parts)().y
                    if (
                        system.matched(
                            orig, recalculated, [obj.scales[n] for n in law.targets]
                        )
                        > 1e-7
                    ):
                        raise ArithmeticError("Altered original graph")
                return {"optimum": optimum, "original": old, "fitted": updated}

            data[k] = locks.stage(dest, k, base, run)
            if k != "rescaled":
                opt = data[k]["optimum"]
                print(
                    key,
                    k,
                    opt["calls"],
                    opt["status"],
                    opt["fit_nmse"],
                    data[k]["fitted"]["warnings"],
                    flush=True,
                )
        checks = {
            phase: system.equality(obj, data["single"][phase], data["rescaled"][phase])
            for phase in ("original", "fitted")
        }
        return ids.write(
            dest / "receipt.json",
            {
                "base": base,
                "controls": checks,
                "calibration": asdict(cal),
                "parts": obj.parts,
                "models": {
                    k: content_hash({"plan": base, "value": v}) for k, v in data.items()
                },
            },
        )[ids.DIGEST]


def read_trial(path: Path, base: str, expected: str | None = None):
    if not expected:
        expected = release.read_json(path / "receipt.json")[ids.DIGEST]
    rec = ids.read(path / "receipt.json", expected)
    if rec["base"] != base or set(rec["models"]) != set(dyn.FAMILIES):
        raise ValueError("Different fit or graph")
    data = {}
    for k, pin in rec["models"].items():
        r = ids.read(path / (k + ".json"), pin)
        if r["plan"] != base:
            raise ValueError("Different fit policy")
        data[k] = r["value"]
    return expected, rec, data


def learn(folder: Path, parent: Path, design_pin: str, workers: int):
    _, _, routes = stage.read(folder, design_pin)
    method = design.method()
    loc = folder / "fits"
    with _lock(loc):
        config = {"design": design_pin, "code": code(), "method": method[ids.DIGEST]}
        pin = ids.write(loc / "plan.json", config)[ids.DIGEST]
        jobs = {
            k: (parent, loc, k, method["tasks"][r["case"]], r, pin)
            for k, r in routes.items()
        }
        result = execute(one, jobs, workers)
        if code() != config["code"]:
            raise ValueError("Fit implementation changed")
        return ids.write(loc / "sealed.json", {"plan": pin, "cases": result})[
            ids.DIGEST
        ]


def inventory(folder: Path, expected: str, method: dict):
    loc = folder / "fits"
    sealed = ids.read(loc / "sealed.json", expected)
    plan = ids.read(loc / "plan.json", sealed["plan"])
    if plan["method"] != method[ids.DIGEST] or plan["code"] != code():
        raise ValueError("Different fitting procedure")
    head, _, routes = stage.read(folder, plan["design"])
    if routes.keys() != sealed["cases"].keys():
        raise ValueError("Wrong cohort")
    data = {}
    for k, ref in sealed["cases"].items():
        base = content_hash([sealed["plan"], k, routes[k]])
        _, record, values = read_trial(loc / k, base, ref)
        data[k] = (record, values)
    return plan["design"], head, routes, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("design")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(learn(args.folder, args.parent, args.design, args.workers))
