"""One cost-limited training fit per distinct offered graph and law."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.formal_ablations import design
from scripts.formal_evaluation import identity as ids
from scripts.graph_family.train import execute
from scripts.graph_release import locks, release
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import fit, signatures, system

from . import binding, catalog, certificate, rational


def allocation(data: dict) -> dict:
    """No proposed law is evaluated on an unrelated role in this comparison."""
    result = {}
    for k, role in data["mapping"].items():
        members = set().union(*data["roles"][role].values())
        if members & signatures.OPERATORS.keys():
            raise ValueError("Attempted refit of an old family")
        result[k] = {n: data["library"][n] for n in sorted(members)}
    return result


def code() -> dict:
    return {
        "files": [
            ids.sha(Path(p))
            for p in (
                __file__,
                binding.__file__,
                certificate.__file__,
                rational.__file__,
            )
        ],
        "fit": fit.code(),
    }


def cache_key(key: str, base: str, spec: dict, link: str, settings: dict) -> str:
    f = certificate.compile_family(spec)
    if "law_" + content_hash(f.key())[:20] != link:
        raise ValueError("Mismatched equation identity")
    return content_hash([settings, key, base, f.key()])


def simulate(obj, cal, spec, *, rows=None, params=None) -> dict:
    """Require a training fit or committed parameters, never both."""
    if (params is None) == (rows is None):
        raise ValueError("Specify only one operation")
    family = certificate.compile_family(spec)
    try:
        law = binding.construct(obj.law, obj.item, obj.events, cal, family)
    except binding.UnsupportedStart as exc:
        return {
            "optimum": None,
            "fitted": {"curves": None, "warnings": [str(exc)], "params": params},
        }
    opt = None
    if rows is not None:
        opt = fit.optimize(law, max(2, obj.parts // 2), rows, obj.scales)
        params = opt["params"]
        if opt["fit_nmse"] is None:
            return {
                "optimum": opt,
                "fitted": {
                    "curves": None,
                    "warnings": ["fit failure"],
                    "params": params,
                },
            }
    kind = "serial" if family.stages == 2 else "single"
    run = system.simulate(obj, law, kind, params)
    return {"optimum": opt, "fitted": run}


def one(
    parent: Path,
    cache: Path,
    route: dict,
    task: dict,
    calibration: dict,
    keys: dict,
    specs: dict,
) -> dict:
    """Share exact duplicates between generators. Record failures as outcomes."""
    refs = {}
    if not specs:
        return refs
    text, rows = release.packet(design.ROOT / "compiled" / route["case"])
    if content_hash([text, rows]) != task["binding"]["public"]:
        raise ValueError("Changed training packet")
    obj = system.bind(parent, route, task, [inputs(row) for row in rows])
    cal = dyn.scale(obj.law, obj.item, rows)
    if cal != dyn.Scale(**calibration):
        raise ValueError("Changed units")
    for name, spec in specs.items():
        key = keys[name]
        loc = cache / key
        with _lock(loc):
            record = locks.stage(
                loc, "fit", key, lambda s=spec: simulate(obj, cal, s, rows=rows)
            )
        refs[name] = content_hash({"plan": key, "value": record})
        opt = record["optimum"] or {}
        print(
            key[:8],
            name,
            opt.get("calls"),
            opt.get("fit_nmse"),
            record["fitted"]["warnings"],
            flush=True,
        )
    return refs


def setup(folder: Path, prev: Path, pin: str, prior: str):
    menu = catalog.read(folder, pin)
    method = design.method()
    d, _, routes, data = fit.inventory(prev, prior, method)
    plan = ids.read(folder.parent / "family_plan.json", menu["plan"])
    old = ids.read(prev / "first_responses.json", plan["original"])
    if (
        plan["mapping"] != menu["mapping"]
        or menu["mapping"].keys() != routes.keys()
        or ids.read(prev / "first_plan.json", old["plan"])["design"] != d
    ):
        raise ValueError("Cohort differs from original questions")
    settings = code()
    graph_laws = allocation(menu)
    keys = {
        k: {
            name: cache_key(k, data[k][0][ids.DIGEST], spec, name, settings)
            for name, spec in items.items()
        }
        for k, items in graph_laws.items()
    }
    meta = {"source": settings, "catalogue": pin, "prior": prior, "keys": keys}
    return meta, method, routes, data, menu, graph_laws


def compute(
    folder: Path, prev: Path, parent: Path, pin: str, prior: str, workers: int
) -> str:
    """Fit on training events only, with no observation reader for other splits."""
    with _lock(folder):
        meta, method, routes, data, _, laws = setup(folder, prev, pin, prior)
        plan = ids.write(folder / "fit_plan.json", meta)[ids.DIGEST]
        todo = {
            k: (
                parent,
                folder.parent / "train_cache",
                r,
                method["tasks"][r["case"]],
                data[k][0]["calibration"],
                meta["keys"][k],
                laws[k],
            )
            for k, r in routes.items()
        }
        refs = execute(one, todo, workers)
        if code() != meta["source"]:
            raise ValueError("Fit logic changed")
        return ids.write(folder / "fitted.json", {"plan": plan, "refs": refs})[
            ids.DIGEST
        ]


def load(folder: Path, prev: Path, pin: str):
    saved = ids.read(folder / "fitted.json", pin)
    first = ids.read(folder / "fit_plan.json", saved["plan"])
    meta, method, routes, data, menu, laws = setup(
        folder, prev, first["catalogue"], first["prior"]
    )
    if (
        first != meta | {ids.DIGEST: saved["plan"]}
        or saved["refs"].keys() != routes.keys()
    ):
        raise ValueError("Different fit plan")
    train = {}
    for k, keys in meta["keys"].items():
        if keys.keys() != saved["refs"][k].keys():
            raise ValueError("Missing fit receipt")
        train[k] = {}
        for name, key in keys.items():
            v = ids.read(
                folder.parent / "train_cache" / key / "fit.json", saved["refs"][k][name]
            )
            if v["plan"] != key:
                raise ValueError("Different training fit")
            train[k][name] = v["value"]
    return first, method, routes, data, menu, laws, train


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("parent", type=Path)
    cli.add_argument("catalogue")
    cli.add_argument("prior")
    cli.add_argument("--workers", type=int, default=1)
    a = cli.parse_args()
    print(compute(a.folder, a.previous, a.parent, a.catalogue, a.prior, a.workers))
