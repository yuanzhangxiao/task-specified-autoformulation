"""Supplementary training profile of saturation strength, independent of Qwen."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import score
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release

from . import dynamics as dyn
from . import fit, system

GRID = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)


def candidate(cal: dyn.Scale, strength: float):
    """Changing the amplitude by 1/k yields x/(1+k|x|) in the original units."""
    if strength not in GRID:
        raise ValueError("Unregistered strength")
    if strength == 0:
        return "single", cal
    return "saturating", replace(cal, amplitude=cal.amplitude / strength)


def check(row: dict, run: dict, rows: list, scales: dict) -> dict:
    nmse = None
    details = None
    if run["curves"] is not None:
        events = [
            score.error(
                r,
                {"status": "forecast", "predicted": y, "warnings": run["warnings"]},
                scales,
            )
            for r, y in zip(rows, run["curves"], strict=True)
        ]
        nmse = fmean(d["nmse"] for d in events)
        details = {k: fmean(d["per_target"][k] for d in events) for k in scales}
    return {
        "nmse": nmse,
        "targets": details,
        "warnings": run["warnings"],
        "gap": run.get("gap"),
        "optimum": row,
    }


def one(parent, folder, key, task, route, record, reference, pin):
    name = route["case"]
    dest = folder / key
    base = content_hash([pin, key, record[ids.DIGEST]])
    with _lock(dest):
        text, rows = release.packet(design.ROOT / "compiled" / name)
        if content_hash([text, rows]) != task["binding"]["public"]:
            raise ValueError("Training rows changed")
        obj = system.bind(parent, route, task, [inputs(r) for r in rows])
        cal = dyn.Scale(**record["calibration"])
        curve = []
        for i, k in enumerate(GRID):

            def run(strength=k):
                kind, units = candidate(cal, strength)
                if strength in (0.0, 1.0):
                    other = reference[kind]
                    observed = check(
                        other["optimum"], other["fitted"], rows, obj.scales
                    )
                else:
                    law = obj.hypothesis(units, kind)
                    opt = fit.optimize(law, max(2, obj.parts // 2), rows, obj.scales)
                    forecasts = system.simulate(obj, law, kind, opt["params"])
                    observed = check(opt, forecasts, rows, obj.scales)
                return {"strength": strength, **observed}

            curve.append(locks.stage(dest, "profile-" + str(i), base, run))
        valid = [
            r
            for r in curve
            if r["nmse"] is not None
            and not r["warnings"]
            and r["optimum"]["status"] > 0
        ]
        best = min(valid, key=lambda r: r["nmse"]) if valid else None
        print(key, best["strength"] if best else "none", flush=True)
        return ids.write(
            dest / "profile.json", {"base": base, "curve": curve, "best": best}
        )[ids.DIGEST]


def plan(pin: str):
    return {
        "fits": pin,
        "code": ids.sha(Path(__file__)),
        "grid": list(GRID),
        "scorer": ids.sha(Path(score.__file__)),
    }


def profile(folder: Path, parent: Path, expected: str, workers: int):
    method = design.method()
    _, _, routes, data = fit.inventory(folder, expected, method)
    loc = folder / "strength"
    with _lock(loc):
        pin = ids.write(loc / "plan.json", plan(expected))[ids.DIGEST]
        tasks = {
            k: (parent, loc, k, method["tasks"][v["case"]], v, *data[k], pin)
            for k, v in routes.items()
        }
        cases = execute(one, tasks, workers)
        return ids.write(loc / "sealed.json", {"plan": pin, "cases": cases})[ids.DIGEST]


def read(folder: Path, pin: str, fit_pin: str, records: dict):
    loc = folder / "strength"
    checked = ids.read(loc / "sealed.json", pin)
    plan_ref = checked["plan"]
    if (
        ids.read(loc / "plan.json", plan_ref) != plan(fit_pin) | {ids.DIGEST: plan_ref}
        or checked["cases"].keys() != records.keys()
    ):
        raise ValueError("Unrelated strength profile")
    out = {}
    for k, ref in checked["cases"].items():
        value = ids.read(loc / k / "profile.json", ref)
        if value["base"] != content_hash([plan_ref, k, records[k][0][ids.DIGEST]]):
            raise ValueError("Swapped calibration")
        out[k] = value
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("fits")
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(profile(args.folder, args.parent, args.fits, args.workers))
