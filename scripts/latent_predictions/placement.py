"""Fit a new readout placement and issue the forecast before outcome scoring."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_hybrid import issue

from . import dynamics as dyn
from . import fit, forecast, readout, selection, stage, system
from . import measurement as m

PLAN = stage.PROTOCOL.with_name("PHASE_C_LATENT_PREDICTIONS_PLACEMENT.md")


def run_one(
    parent: Path,
    loc: Path,
    key: str,
    pin: str,
    route: dict,
    task: dict,
    calibration: dict,
    schedules=None,
    trained=None,
):
    training = schedules is None
    if training != (trained is None):
        raise ValueError("Expected previously fitted training coefficients")
    dest = loc / key

    def compute():
        cal = dyn.Scale(**calibration)
        if training:
            text, rows = release.packet(design.ROOT / "compiled" / route["case"])
            if content_hash([text, rows]) != task["binding"]["public"]:
                raise ValueError("Changed training input")
            events = [inputs(r) for r in rows]
        else:
            events = schedules
        obj = system.bind(parent, route, task, events)
        if training and dyn.scale(obj.law, obj.item, rows) != cal:
            raise ValueError("Wrong scales")
        opt = None
        if not training:
            rec = ids.read(dest / "train.json", trained)["value"]
            if not rec["optimum"]:
                return rec
            opt = rec["optimum"]
        try:
            law = readout.construct(obj.law, obj.item, events, cal)
        except readout.UnsupportedStart:
            return {
                "optimum": opt,
                "fitted": {"warnings": ["unsupported_start"], "curves": None},
            }
        if training:
            opt = fit.optimize(law, max(2, obj.parts // 2), rows, obj.scales)
        return {
            "optimum": opt,
            "fitted": system.simulate(obj, law, "readout", opt["params"]),
        }

    with _lock(dest):
        ref = content_hash([pin, key])
        result = locks.stage(dest, "train" if training else "val", ref, compute)
        return content_hash({"plan": ref, "value": result})


def choose(context, models, after):
    menu, channel, sd = context
    tests = m.field(menu, channel, sd, models["saturating"]["fitted"], after)
    best = m.pick(menu, tests, menu.entries)
    return asdict(best) if best else None


def inputs_and_code(fit_pin: str):
    return {
        "fits": fit_pin,
        "protocol": ids.sha(PLAN),
        "code": [
            ids.sha(Path(z.__file__)) for z in (readout, selection, forecast, m, issue)
        ],
        "module": ids.sha(Path(__file__)),
    }


def seal_choices(folder, pin, method, routes, data, train):
    _, public, _ = issue.packets(method, "train")
    choices = {}
    for key, route in routes.items():
        info = ids.read(folder / key / "train.json", train[key])
        if info["plan"] != content_hash([pin, key]):
            raise ValueError("Swapped training forecasts")
        task = method["tasks"][route["case"]]
        context = selection.make_menu(route, task, public)
        choices[key] = choose(context, data[key][1], info["value"]["fitted"])
    return {"plan": pin, "train": train, "measurements": choices}


def build(root: Path, parent: Path, fit_pin: str, workers: int):
    method = design.method()
    _, _, routes, data = fit.inventory(root, fit_pin, method)
    loc = root / "placement"
    with _lock(loc):
        header = ids.write(loc / "plan.json", inputs_and_code(fit_pin))[ids.DIGEST]
        jobs = {
            k: (
                parent,
                loc,
                k,
                header,
                r,
                method["tasks"][r["case"]],
                data[k][0]["calibration"],
            )
            for k, r in routes.items()
        }
        train = execute(run_one, jobs, workers)
        fixed = seal_choices(loc, header, method, routes, data, train)
        choices = ids.write(loc / "choices.json", fixed)[ids.DIGEST]
        print(choices, flush=True)
        idx, _, schedules, _ = forecast.schedules(method)
        val_pin = content_hash([choices, idx[ids.DIGEST]])
        requests = {
            k: (
                parent,
                loc,
                k,
                val_pin,
                r,
                task,
                cal,
                schedules[task["binding"]["public"]],
                train[k],
            )
            for k, (_, _, _, _, r, task, cal) in jobs.items()
        }
        issued = execute(run_one, requests, workers)
        return ids.write(
            loc / "issued.json", {"choice": choices, "plan": val_pin, "val": issued}
        )[ids.DIGEST]


def verify(root: Path, pin: str, fit_pin: str, method, routes, train, idx):
    loc = root / "placement"
    record = ids.read(loc / "issued.json", pin)
    choices = ids.read(loc / "choices.json", record["choice"])
    header = ids.read(loc / "plan.json", choices["plan"])
    if (
        header != inputs_and_code(fit_pin) | {ids.DIGEST: choices["plan"]}
        or content_hash([record["choice"], idx]) != record["plan"]
        or record["val"].keys() != routes.keys()
        or choices["train"].keys() != routes.keys()
        or choices
        != seal_choices(loc, choices["plan"], method, routes, train, choices["train"])
        | {ids.DIGEST: record["choice"]}
    ):
        raise ValueError("Wrong experiment bindings")
    output = {"train": {}, "val": {}}
    for k in routes:
        for split, head in (("train", choices), ("val", record)):
            item = ids.read(loc / k / (split + ".json"), head[split][k])
            if item["plan"] != content_hash([head["plan"], k]):
                raise ValueError("Wrong graph")
            cur = item["value"]
            if (
                cur["fitted"]["curves"]
                and cur["fitted"]["params"] != cur["optimum"]["params"]
            ):
                raise ValueError("Changed coefficients")
            output[split][k] = cur
        if output["val"][k]["optimum"] != output["train"][k]["optimum"]:
            raise ValueError("Changed training fit")
    return choices["measurements"], output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("fits")
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    print(build(a.root, a.parent, a.fits, a.workers))
