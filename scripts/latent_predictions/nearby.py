"""Try to falsify a fitted contrast by varying log gain and log response time."""

from __future__ import annotations

import argparse
import itertools
import math
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.formal_evaluation import requests
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_hybrid import issue, search

from . import dynamics as dyn
from . import fit, measurement, selection, stage, system


def grid(center: list[float]) -> list[list[float]]:
    """Distance to the boundary handles rates near the edge of the domain."""
    if len(center) != 2 or any(not -dyn.LIMIT <= v <= dyn.LIMIT for v in center):
        raise ValueError("Out of range")
    seen = {tuple(center): None}
    for moves in itertools.product((-1, 0, 1), repeat=2):
        for frac in (1 / 128, 1 / 32, 1 / 8, 1 / 2):
            point = tuple(
                x + frac * (s * dyn.LIMIT - x) if s else x
                for s, x in zip(moves, center, strict=True)
            )
            seen[point] = None
    return [list(p) for p in seen]


def features(menu, target: str, rows: list, scales: dict, run: dict) -> dict:
    """Keep summaries only, using the same integration checks as the primary fits."""
    base = {k: run[k] for k in ("params", "gap", "warnings") if k in run}
    if run["warnings"] or not run["curves"]:
        return base | {"nmse": None, "values": []}
    predicted = run["curves"]
    nmse = fmean(
        score.error(
            obs, {"status": "forecast", "predicted": y, "warnings": []}, scales
        )["nmse"]
        for obs, y in zip(rows, predicted, strict=True)
    )
    values = [menu.value(w, predicted[w.event_index][target]) for w in menu.index]
    return base | {"nmse": nmse, "values": values}


def eligible(points):
    """A nearby point must be comparable within its own family."""
    center = points[0]["nmse"]
    if center is None:
        return []
    return [
        p
        for p in points
        if p["nmse"] is not None
        and p["nmse"] <= center + search.band(center, p["nmse"])
    ]


def bounds(panel: dict, location: dict, rival: str, sd: float) -> dict:
    """Return witness pairs in the original units. Preserve the rescaling link."""
    if not 0 < sd < math.inf or rival not in dyn.FAMILIES[1:]:
        raise ValueError("Unrecognized comparison")
    idx = panel["windows"].index(location)
    a = eligible(panel["single"])
    b = a if rival == "rescaled" else eligible(panel[rival])
    if not a or not b:
        return {"issue": "unusable_fit"}

    def witness(x, y):
        diff = (x["values"][idx] - y["values"][idx]) / sd
        return {
            "signed_gap": diff,
            "guard": max(1e-8, 4 * (x["gap"] + y["gap"])),
            "params": [x["params"], y["params"]],
            "scores": [x["nmse"], y["nmse"]],
        }

    pairs = zip(a, b, strict=True) if a is b else itertools.product(a, b)
    rows = [witness(x, y) for x, y in pairs]
    lo = min(rows, key=lambda r: r["signed_gap"])
    hi = max(rows, key=lambda r: r["signed_gap"])
    dirs = {measurement.direction(r["signed_gap"], 0, r["guard"]) for r in rows}
    return {
        "issue": None,
        "counts": [len(a), len(b)],
        "low": lo,
        "high": hi,
        "directions": sorted(dirs),
        "reversed": set(selection.RELATIONS) <= dirs,
    }


def one(parent, loc, pin, k, r, task, record, models, events, schedules):
    dest = loc / k
    tag = task["binding"]["public"]
    base = content_hash([pin, k, record[ids.DIGEST]])
    with _lock(dest):
        text, rows = release.packet(design.ROOT / "compiled" / r["case"])
        if content_hash([text, rows]) != tag or [inputs(obs) for obs in rows] != events:
            raise ValueError("Unmatched training order")
        obj = system.bind(parent, r, task, events)
        cal = dyn.Scale(**record["calibration"])
        menu, target, _ = selection.make_menu(r, task, {"batch": {tag: schedules}})
        summary = {"windows": [asdict(w) for w in menu.index]}
        for family in dyn.FAMILIES:
            if family == "rescaled":
                continue
            law = obj.hypothesis(cal, family)
            center = models[family]["fitted"]
            records = []
            for i, params in enumerate(grid(center["params"])):

                def point(params=params, j=i, law=law, f=family, c=center):
                    pred = c if not j else system.simulate(obj, law, f, params)
                    return features(menu, target, rows, obj.scales, pred)

                records.append(locks.stage(dest, f"{family}-{i}", base, point))
            summary[family] = records
        print(k, [len(eligible(summary[f])) for f in dyn.FAMILIES[:-1]], flush=True)
        return ids.write(dest / "index.json", {"plan": base, "results": summary})[
            ids.DIGEST
        ]


def plan(ref: str):
    return {
        "fits": ref,
        "code": ids.sha(Path(__file__)),
        "plan": ids.sha(
            stage.PROTOCOL.with_name("PHASE_C_LATENT_PREDICTIONS_SENSITIVITY.md")
        ),
        "extra": [
            ids.sha(Path(m.__file__))
            for m in (score, search, measurement, selection, requests)
        ],
    }


def run(folder: Path, parent: Path, ref: str, workers: int):
    method = design.method()
    _, _, routes, data = fit.inventory(folder, ref, method)
    _, public, _ = issue.packets(method, "train")
    schedules = requests.schedules(method, public)
    loc = folder / "nearby"
    with _lock(loc):
        pin = ids.write(loc / "plan.json", plan(ref))[ids.DIGEST]
        work = {}
        for k, r in routes.items():
            task = method["tasks"][r["case"]]
            tag = task["binding"]["public"]
            work[k] = (
                parent,
                loc,
                pin,
                k,
                r,
                task,
                *data[k],
                schedules[tag],
                public["batch"][tag],
            )
        cases = execute(one, work, workers)
        return ids.write(loc / "sealed.json", {"plan": pin, "cases": cases})[ids.DIGEST]


def read(folder: Path, ref: str, fit_pin: str, records: dict):
    loc = folder / "nearby"
    header = ids.read(loc / "sealed.json", ref)
    pin = header["plan"]
    if (
        ids.read(loc / "plan.json", pin) != plan(fit_pin) | {ids.DIGEST: pin}
        or header["cases"].keys() != records.keys()
    ):
        raise ValueError("Wrong nearby parameter study")
    panels = {}
    for k, tag in header["cases"].items():
        panel = ids.read(loc / k / "index.json", tag)
        if panel["plan"] != content_hash([pin, k, records[k][0][ids.DIGEST]]):
            raise ValueError("Unrelated fit")
        panels[k] = panel["results"]
    return panels


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("fits")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(run(args.folder, args.parent, args.fits, args.workers))
