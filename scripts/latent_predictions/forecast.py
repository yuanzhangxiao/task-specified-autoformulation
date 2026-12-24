"""Precompute the entire fixed validation menu from input schedules only."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import requests
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.latent_hybrid import issue

from . import dynamics as dyn
from . import fit, system


def one(
    folder: Path,
    parent: Path,
    pin: str,
    key: str,
    route: dict,
    task: dict,
    events: list,
    record: dict,
    params: dict,
    original: list,
) -> str:
    base = content_hash([pin, key, record[ids.DIGEST], events, params])
    dest = folder / key
    with _lock(dest):

        def run():
            sys = system.bind(parent, route, task, events)
            cal = dyn.Scale(**record["calibration"])
            families = {}
            for k in dyn.FAMILIES:
                law = sys.hypothesis(cal, k)
                families[k] = {
                    phase: system.simulate(sys, law, k, v)
                    for phase, v in params[k].items()
                }
            checks = {
                phase: system.equality(
                    sys, families["single"][phase], families["rescaled"][phase]
                )
                for phase in ("original", "fitted")
            }
            difference = None
            if not route["extra"]:
                curves = families["single"]["original"]["curves"]
                targets = sys.law.targets

                def array(series):
                    return np.vstack(
                        [np.column_stack([r[t] for t in targets]) for r in series]
                    )

                difference = system.matched(
                    array(curves),
                    array([r["predicted"] for r in original]),
                    [sys.scales[n] for n in targets],
                )
                if difference > 1e-7:
                    raise ArithmeticError("Frozen reference changed")
            return {
                "calibration": asdict(cal),
                "models": families,
                "controls": checks,
                "reference_gap": difference,
            }

        v = locks.stage(dest, "predictions", base, run)
        return content_hash({"plan": base, "value": v})


def schedules(method: dict):
    index, public, reference = issue.packets(method, "val")
    return index, public, requests.schedules(method, public), reference


def parameters(learned: dict):
    return {
        k: {phase: item[phase]["params"] for phase in ("original", "fitted")}
        for k, item in learned.items()
    }


def plan(fit_pin: str, index: dict):
    return {
        "fits": fit_pin,
        "code": ids.sha(Path(__file__)),
        "input_code": ids.sha(Path(issue.__file__)),
        "intake": index[ids.DIGEST],
        "split": "val",
    }


def run(folder: Path, parent: Path, fit_pin: str, workers: int):
    method = design.method()
    _, _, routes, data = fit.inventory(folder, fit_pin, method)
    index, _, events, reference = schedules(method)
    dest = folder / "issued"
    with _lock(dest):
        pin = ids.write(dest / "plan.json", plan(fit_pin, index))[ids.DIGEST]
        work = {}
        for k, r in routes.items():
            task = method["tasks"][r["case"]]
            tag = task["binding"]["public"]
            record, models = data[k]
            work[k] = (
                dest,
                parent,
                pin,
                k,
                r,
                task,
                events[tag],
                record,
                parameters(models),
                reference["predictions"][tag],
            )
        receipts = execute(one, work, workers)
        return ids.write(dest / "sealed.json", {"plan": pin, "cases": receipts})[
            ids.DIGEST
        ]


def read(folder: Path, forecast_pin: str, method: dict):
    """Authenticate every held-out prediction before a score is computed."""
    loc = folder / "issued"
    sealed = ids.read(loc / "sealed.json", forecast_pin)
    config = ids.read(loc / "plan.json", sealed["plan"])
    fit_pin = config["fits"]
    _, _, routes, data = fit.inventory(folder, fit_pin, method)
    index, public, events, _ = schedules(method)
    if (
        config != plan(fit_pin, index) | {ids.DIGEST: sealed["plan"]}
        or sealed["cases"].keys() != routes.keys()
    ):
        raise ValueError("Different evaluation data or roster")
    held = {}
    for k, r in routes.items():
        case = method["tasks"][r["case"]]
        schedules_ = events[case["binding"]["public"]]
        receipt, models = data[k]
        tag = ids.read(loc / k / "predictions.json", sealed["cases"][k])
        if tag["plan"] != content_hash(
            [sealed["plan"], k, receipt[ids.DIGEST], schedules_, parameters(models)]
        ):
            raise ValueError("Predictions on different inputs")
        held[k] = tag["value"]
    return fit_pin, index, public, routes, held


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("fits")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.folder, args.parent, args.fits, args.workers))
