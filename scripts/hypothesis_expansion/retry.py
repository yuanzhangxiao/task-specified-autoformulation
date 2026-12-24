"""Training-only retry after initial overflow, separate from the registered results."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import fit, system

from . import binding, certificate, refit


def optimize(engine, truth, weights, budget: int):
    """Try weaker gain, then a longer time scale. Charge each probe to the cap."""
    if engine.calls or not 1 <= budget < fit.BUDGET:
        raise ValueError("Expected an unused engine and a remaining budget")
    cache = {}
    trace = []

    def evaluate(z):
        key = tuple(z)
        if key not in cache:
            if engine.calls >= budget:
                raise ArithmeticError("Budget exhausted")
            val = None
            try:
                y, jac = engine(z)
                r = ((y - truth) * weights).ravel()
                grad = (jac * weights[:, :, None]).reshape(-1, 2)
                loss = float(r @ r)
                if math.isfinite(loss) and np.isfinite(grad).all():
                    val = r, grad, loss
            except (ArithmeticError, np.linalg.LinAlgError):
                pass
            cache[key] = val
            trace.append({"z": list(key), "loss": val[-1] if val else None})
        val = cache[key]
        if not val:
            raise ArithmeticError("No finite simulation")
        return val

    def residual(z):
        # A nonfinite trial shortens the trust-region step. It cannot win.
        try:
            return evaluate(z)[0]
        except ArithmeticError:
            return np.full(truth.size, np.inf)

    reason = "no_start"
    for t in (0.0, 0.5, 1.0):
        for g in (-0.5, -1.0):
            if engine.calls >= budget:
                break
            start = np.array([g, t])
            try:
                evaluate(start)
            except ArithmeticError:
                continue
            reason = "probe"
            if engine.calls < budget:
                try:
                    res = least_squares(
                        residual,
                        start,
                        jac=lambda z: evaluate(z)[1],
                        bounds=(-1.0, 1.0),
                        gtol=1e-11,
                        x_scale="jac",
                        max_nfev=budget - engine.calls + 1,
                    )
                    reason = str(res.status)
                except (ArithmeticError, np.linalg.LinAlgError):
                    reason = "interrupted"
            break
        if reason != "no_start":
            break
    if engine.calls > budget:
        raise ArithmeticError("Retry exceeded budget")
    values = [(v[-1], k) for k, v in cache.items() if v is not None]
    base = {
        "trace": trace,
        "status": reason,
        "calls": engine.calls,
        "extra_integrations": engine.forward.calls if engine.forward else 0,
    }
    if not values:
        return base | {"params": None}
    loss, z = min(values)
    return base | {"params": (dyn.LIMIT * np.array(z)).tolist(), "loss": loss}


def run_law(obj, cal, rows, task):
    """This task receives training events only and never changes primary choices."""
    spec, prior = task
    if prior["fit_nmse"] is not None or not 1 <= prior["calls"] < fit.BUDGET:
        raise ValueError("An initial failure with budget remaining is required")
    family = certificate.compile_family(spec)
    law = binding.construct(obj.law, obj.item, obj.events, cal, family)
    eng, truth, weights = fit.objective(law, prior["fit_parts"], rows, obj.scales)
    out = optimize(eng, truth, weights, fit.BUDGET - prior["calls"])
    out["combined_calls"] = prior["calls"] + out["calls"]
    if out["params"] is not None:
        try:
            run = system.simulate(
                obj, law, "serial" if family.stages == 2 else "single", out["params"]
            )
        except ValueError as exc:
            if str(exc) != "Invalid integration resolution" or obj.parts != 64:
                raise
            run = {"curves": None, "warnings": ["grid limit"]}
        out["warnings"] = run["warnings"]
        if run["curves"]:
            y = np.vstack(
                [np.column_stack([e[k] for k in law.targets]) for e in run["curves"]]
            )
            out["verified_loss"] = float(np.sum(((y - truth) * weights) ** 2))
    return out


def one(parent, folder, route, task, work, pin):
    text, rows = release.packet(design.ROOT / "compiled" / route["case"])
    if content_hash([text, rows]) != task["binding"]["public"]:
        raise ValueError("Different public training data")
    obj = system.bind(parent, route, task, [inputs(r) for r in rows])
    cal = dyn.scale(obj.law, obj.item, rows)
    with _lock(folder):
        return {
            k: locks.stage(
                folder,
                k,
                content_hash([pin, k, v]),
                lambda item=v: run_law(obj, cal, rows, item),
            )
            for k, v in work.items()
        }


def run(
    folder: Path, prev: Path, parent: Path, pin: str, workers: int, debit: int = 0
) -> str:
    _, method, links, _, _, laws, train = refit.load(folder, prev, pin)
    if debit < 0 or debit >= fit.BUDGET - 1:
        raise ValueError("Invalid evaluation debit")
    settings = {
        "fit": pin,
        "source": ids.sha(Path(__file__)),
        "selection": False,
        "debit": debit,
    }
    jobs = {}
    for k, link in links.items():
        work = {
            n: (laws[k][n], v["optimum"] | {"calls": v["optimum"]["calls"] + debit})
            for n, v in train[k].items()
            if v["optimum"] and v["optimum"]["fit_nmse"] is None
        }
        if work:
            jobs[k] = (
                parent,
                folder / "retry_refined" / k,
                link,
                method["tasks"][link["case"]],
                work,
                content_hash([settings, k]),
            )
    results = execute(one, jobs, workers)
    with _lock(folder):
        return ids.write(
            folder / "retry_refined.json", settings | {"results": results}
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("pin")
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--debit", type=int, default=0)
    a = cli.parse_args()
    print(run(a.folder, a.previous, a.parent, a.pin, a.workers, a.debit))
