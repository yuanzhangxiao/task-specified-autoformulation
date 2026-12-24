"""Issue every transferable fit on development schedules, with choices fixed."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import forecast, system

from . import decide, refit


def one(
    parent: Path,
    folder: Path,
    route: dict,
    task: dict,
    events: list,
    calibration: dict,
    entries: dict,
) -> dict:
    """Expose only public schedules, the starting law and committed parameters."""
    if not entries:
        return {}
    obj = system.bind(parent, route, task, events)
    cal = dyn.Scale(**calibration)
    issued = {}
    for law, rec in entries.items():
        where = folder / rec["key"]
        with _lock(where):
            value = locks.stage(
                where,
                "issued",
                rec["key"],
                lambda r=rec: refit.simulate(obj, cal, r["spec"], params=r["params"])[
                    "fitted"
                ],
            )
        if value["params"] != rec["params"]:
            raise ValueError("Different issued parameters")
        issued[law] = content_hash({"plan": rec["key"], "value": value})
    return issued


def roster(data: tuple):
    """A model without even a finite training fit has no validation parameters."""
    first, method, routes, _, _, laws, models, *_ = data
    index, _, events, _ = forecast.schedules(method)
    entries = {}
    for k, link in routes.items():
        task = method["tasks"][link["case"]]
        schedules = events[task["binding"]["public"]]
        entries[k] = {}
        for law, spec in laws[k].items():
            fitted = models[k][law]
            if fitted["optimum"] is None or fitted["optimum"]["fit_nmse"] is None:
                continue
            params = fitted["optimum"]["params"]
            if fitted["fitted"]["params"] != params:
                raise ValueError("Changed training coefficients")
            key = content_hash(
                [
                    first["keys"][k][law],
                    index[ids.DIGEST],
                    schedules,
                    params,
                    ids.sha(Path(__file__)),
                ]
            )
            entries[k][law] = {"spec": spec, "params": params, "key": key}
    return index, events, entries


def run(folder: Path, prev: Path, parent: Path, decision: str, workers: int) -> str:
    with _lock(folder):
        _, data = decide.verify(folder, prev, decision)
        _, method, routes, old, *_ = data
        index, events, entries = roster(data)
        todo = {}
        for k, link in routes.items():
            task = method["tasks"][link["case"]]
            todo[k] = (
                parent,
                folder.parent / "val_cache",
                link,
                task,
                events[task["binding"]["public"]],
                old[k][0]["calibration"],
                entries[k],
            )
        forecasts = execute(one, todo, workers)
        return ids.write(
            folder / "issued.json",
            {
                "decisions": decision,
                "index": index[ids.DIGEST],
                "issued": forecasts,
                "source": ids.sha(Path(__file__)),
            },
        )[ids.DIGEST]


def read(folder: Path, prev: Path, pin: str):
    """Check the paid-for fits again before consulting development outcomes."""
    record = ids.read(folder / "issued.json", pin)
    if record["source"] != ids.sha(Path(__file__)):
        raise ValueError("Issuer changed")
    decisions, data = decide.verify(folder, prev, record["decisions"])
    index, _, entries = roster(data)
    if (
        record["index"] != index[ids.DIGEST]
        or entries.keys() != record["issued"].keys()
    ):
        raise ValueError("Different evaluation cohort")
    new = {}
    for k, law_rows in data[5].items():
        panel = record["issued"][k]
        if panel.keys() != entries[k].keys():
            raise ValueError("Missing issued law")
        new[k] = {}
        for law in law_rows:
            if law in panel:
                rec = entries[k][law]
                path = folder.parent / "val_cache" / rec["key"] / "issued.json"
                v = ids.read(path, panel[law])
                if v["plan"] != rec["key"] or v["value"]["params"] != rec["params"]:
                    raise ValueError("Mismatched forecast")
                new[k][law] = {"fitted": v["value"]}
            else:
                new[k][law] = {
                    "fitted": {
                        "curves": None,
                        "warnings": ["no training fit"],
                        "params": None,
                    }
                }
    return decisions, data, new


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("parent", type=Path)
    p.add_argument("decisions")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(run(a.folder, a.previous, a.parent, a.decisions, a.workers))
