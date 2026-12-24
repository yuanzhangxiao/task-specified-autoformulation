"""Combine the input transformation with the serial state operator in all graphs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import casadi as ca

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.shape_screen.flow import Law

from . import dynamics as dyn
from . import first, fit, forecast, system

FAMILY = "serial_saturating"


def compose(law: Law, item: dict, events: list, cal: dyn.Scale) -> Law:
    """Apply saturation to the upstream stage only, in its own units.

    For one stage, the change of RHS in solver units is Δf. Multiplying by
    the internal-to-h scale gives Δḣ. The first of two stages has half the
    mean delay, so the input transformation contributes 2Δḣ to its rate.
    """
    base, serial, limited = [
        dyn.compile_law(law, item, events, cal, k)
        for k in ("single", "serial", "saturating")
    ]
    j = law.levels.index(item["hidden"])
    x, u, p, e = [
        ca.SX.sym(label, serial.core.size1_in(i)) for i, label in enumerate("xupe")
    ]
    rates, out, levels = serial.core(x, u, p, e)
    delta = limited.core(x[:-1], u, p, e)[0][j] - base.core(x[:-1], u, p, e)[0][j]
    rates[-1] += 2 * item["scale"] / cal.amplitude * delta
    core = ca.Function("composed_response", [x, u, p, e], [rates, out, levels])
    return replace(serial, core=core)


def train(
    parent: Path,
    loc: Path,
    pin: str,
    key: str,
    route: dict,
    task: dict,
    calibration: dict,
):
    dest = loc / key
    with _lock(dest):

        def run():
            text, rows = release.packet(design.ROOT / "compiled" / route["case"])
            if content_hash([text, rows]) != task["binding"]["public"]:
                raise ValueError("Changed training inputs")
            obj = system.bind(parent, route, task, [inputs(row) for row in rows])
            cal = dyn.Scale(**calibration)
            if dyn.scale(obj.law, obj.item, rows) != cal:
                raise ValueError("Changed normalization")
            law = compose(obj.law, obj.item, obj.events, cal)
            opt = fit.optimize(law, max(2, obj.parts // 2), rows, obj.scales)
            ts = system.simulate(obj, law, "serial", opt["params"])
            return {"optimum": opt, "fitted": ts}

        ref = content_hash([pin, key])
        result = locks.stage(dest, "train", ref, run)
        return content_hash({"plan": ref, "value": result})


def issue(parent, loc, pin, key, route, task, calibration, events, train_tag):
    dest = loc / key
    with _lock(dest):

        def run():
            params = ids.read(dest / "train.json", train_tag)["value"]["optimum"][
                "params"
            ]
            obj = system.bind(parent, route, task, events)
            law = compose(obj.law, obj.item, events, dyn.Scale(**calibration))
            return {"fitted": system.simulate(obj, law, "serial", params)}

        ref = content_hash([pin, key])
        result = locks.stage(dest, "val", ref, run)
        return content_hash({"plan": ref, "value": result})


def settings(fit_pin: str):
    return {
        "source": ids.sha(Path(__file__)),
        "protocol": ids.sha(first.PLAN),
        "schedule_code": ids.sha(Path(forecast.__file__)),
        "fits": fit_pin,
    }


def build(folder: Path, parent: Path, ref: str, workers: int):
    method = design.method()
    _, _, routes, data = fit.inventory(folder, ref, method)
    loc = folder / "combination"
    with _lock(loc):
        pin = ids.write(loc / "plan.json", settings(ref))[ids.DIGEST]
        work = {
            k: (
                parent,
                loc,
                pin,
                k,
                r,
                method["tasks"][r["case"]],
                data[k][0]["calibration"],
            )
            for k, r in routes.items()
        }
        training = execute(train, work, workers)
        saved = ids.write(loc / "learned.json", {"plan": pin, "train": training})[
            ids.DIGEST
        ]
        print(saved, flush=True)
        index, _, events, _ = forecast.schedules(method)
        fixed = content_hash([saved, index[ids.DIGEST]])
        jobs = {
            k: (
                parent,
                loc,
                fixed,
                k,
                r,
                task,
                cal,
                events[task["binding"]["public"]],
                training[k],
            )
            for k, (_, _, _, _, r, task, cal) in work.items()
        }
        validation = execute(issue, jobs, workers)
        return ids.write(
            loc / "sealed.json", {"plan": fixed, "training": saved, "val": validation}
        )[ids.DIGEST]


def read(
    folder: Path, pin: str, fit_pin: str, keys, validation_id: str | None = None
) -> dict:
    """Allow the nomination stage to read training simulations alone."""
    loc = folder / "combination"
    sealed = ids.read(loc / "sealed.json", pin)
    learned = ids.read(loc / "learned.json", sealed["training"])
    plan = ids.read(loc / "plan.json", learned["plan"])
    if (
        plan != settings(fit_pin) | {ids.DIGEST: learned["plan"]}
        or set(keys) != learned["train"].keys()
        or set(keys) != sealed["val"].keys()
    ):
        raise ValueError("Wrong source models")
    public = sealed["plan"]
    if (
        validation_id is not None
        and content_hash([sealed["training"], validation_id]) != public
    ):
        raise ValueError("Wrong issued panel")
    data = {"train": {}, "val": {}}
    for k in keys:
        for split, tag, ref in (
            ("train", learned["train"][k], learned["plan"]),
            ("val", sealed["val"][k], public),
        ):
            if split == "val" and validation_id is None:
                continue
            item = ids.read(loc / k / (split + ".json"), tag)
            if item["plan"] != content_hash([ref, k]):
                raise ValueError("Swapped graph")
            data[split][k] = item["value"]
            if (
                split == "val"
                and item["value"]["fitted"]["params"]
                != data["train"][k]["optimum"]["params"]
            ):
                raise ValueError("Changed fit after training")
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("fits")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(build(args.folder, args.parent, args.fits, args.workers))
