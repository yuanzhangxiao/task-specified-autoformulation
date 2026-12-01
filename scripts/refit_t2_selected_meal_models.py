"""Refit a frozen meal-model choice with its four selection events added to fitting."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_curve_guard as study
from scripts import run_t2_meal_response_capacity as capacity

prior = capacity.prior
local = capacity.local
DEFAULT = capacity.DEFAULT.parent / "t2-meal-postselection-refit-20261201"


def refit_ids(panel: dict) -> list[str]:
    """Verify that only the two development roles enter the larger cohort."""
    fit, select, assess = (
        panel[k + "_ids"] for k in ("fit", "selection", "assessment")
    )
    ids = [*fit, *select, *assess]
    if (
        list(map(len, (fit, select, assess))) != [8, 4, 4]
        or len(set(ids)) != 16
        or not all(i.startswith("train_") for i in ids)
    ):
        raise ValueError("Expected 16 distinct training events in the 8/4/4 roles")
    return sorted([*fit, *select])


def weights_only(model: dict, rows: list[dict]) -> dict:
    """Refit the two response vectors with centers and parent fixed."""
    ids = [r["trajectory_id"] for r in rows]
    if (
        len(set(ids)) != len(ids)
        or not all(i.startswith("train_") for i in ids)
        or not set(model["fit_ids"]) <= set(ids)
    ):
        raise ValueError(
            "Response refit needs a superset of the original training events"
        )
    ref = model["reference"]
    sys, x, gate = local.coordinates(ref, rows)
    c, scale = (np.asarray(model[k]) for k in ("centers", "scale"))
    kernel = local.basis(x, gate, c, scale, model["width"])
    response = local._lag_basis(kernel, sys.forcing.dt)
    view = slice(None, None, sys.forcing.substeps)
    ins, u = (
        np.stack([local.hist.sequence.base.ode._vector(r, "targets", k) for r in rows])
        for k in ("I", "U")
    )
    base = local._base_i(sys)
    if np.minimum(ins.min(), base.min()) <= 0:
        raise ValueError("Local response requires positive insulin")
    w = np.maximum(0.15, ins / ref["parent"]["scales"]["I"])
    a = local._ridge(
        response[:, view][:, 1:], np.log(ins / base[:, view])[:, 1:], w[:, 1:]
    )
    simulated = base * np.exp(np.clip(response @ a, -3, 3))
    d = (
        u - (sys.forcing.uii + local._disposal(sys, simulated))[:, view]
    ) / sys.disposal_scale
    b = local._ridge(kernel[:, view][:, 1:], d[:, 1:], np.ones_like(d[:, 1:]))
    return model | {"alpha": a.tolist(), "beta": b.tolist(), "fit_ids": ids}


def score_groups(events: dict, rows: dict) -> dict:
    """Report quality separately on the intervention with no fit-cohort example."""
    groups = {"all": list(events), "meal_only": [], "infusion": [], "no_meal": []}
    for i, e in events.items():
        active = np.any(rows[i]["inputs"][prior.base.INFUSION])
        name = "infusion" if active else ("meal_only" if e["meal_count"] else "no_meal")
        groups[name].append(i)
    return {
        g: study.aggregate({i: events[i] for i in ids})
        for g, ids in groups.items()
        if ids
    }


def old_selection(
    key: str, root: Path, lock: dict, plan: dict
) -> tuple[str, dict, str]:
    choice = sealed_read(root / "choices" / (key + ".json"))
    if (
        choice["artifact_sha256"] != lock[key]
        or choice["inputs"]["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Changed capacity selection")
    name = choice["value"]["selected"]
    if name not in {str(k) for k in local.SIZES}:
        raise ValueError("This refit comparison requires an existing choice of size")
    fit = sealed_read(root / "fits" / key / (name + ".json"))
    if fit["artifact_sha256"] != choice["inputs"][name]:
        raise ValueError("Changed selected endpoint")
    return name, fit["value"], fit["artifact_sha256"]


def run(dest: Path, root: Path = capacity.DEFAULT) -> dict:
    """Lock all endpoints before accessing outcomes of omitted training schedules."""
    rows = prior.base.load_rows()
    source, choices = (
        sealed_read(root / name) for name in ("plan.json", "choices.json")
    )
    if source["training"] != content_sha256(rows):
        raise ValueError("Capacity study used different training events")
    panels = prior.panels(set(rows))
    if any(panel != source["panels"].get(key) for key, panel in panels.items()):
        raise ValueError("Registered folds have changed")
    arms = ("original8", "weights12", "family12", "parent8", "parent12")
    source_hashes = {
        p.name: prior.seq.metrics.prior._hash(p)
        for p in (
            Path(__file__),
            Path(local.__file__),
            Path(prior.__file__),
            Path(study.__file__),
            Path(capacity.__file__),
            Path(prior.base.basal.__file__),
            Path(prior.seq.__file__),
            Path(local.hist.__file__),
            Path(prior.base.ode.__file__),
            Path(capacity.audit.__file__),
        )
    }
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-refit-after-size-selection-1",
            "training": source["training"],
            "source_plan": source["artifact_sha256"],
            "source_choices": choices["artifact_sha256"],
            "panels": panels,
            "arms": list(arms),
            "code": source_hashes,
            "rule": (
                "Keep the chosen capacity. Add the four selection events when "
                "refitting coefficients alone or refitting the entire family. "
                "Score both using the original eight-event variances."
            ),
        },
    )
    models, manifests = {}, {}
    for key, panel in panels.items():
        ids = refit_ids(panel)
        name, old, old_hash = old_selection(key, root, choices, source)
        if set(old["fit_ids"]) != set(panel["fit_ids"]) or set(
            old["reference"]["parent"]["fit_ids"]
        ) != set(panel["fit_ids"]):
            raise ValueError("Source fitter saw different trajectories")
        fitrows = [rows[i] for i in ids]
        links = {"plan": plan["artifact_sha256"], "old": old_hash, "fit_ids": ids}
        parent = prior.cached(
            dest / "fits" / key / "parent12.json",
            links,
            lambda fitrows=fitrows, key=key: prior.parent_endpoint(
                fitrows, dest, key, plan["artifact_sha256"]
            ),
        )
        weights = prior.cached(
            dest / "fits" / key / "weights12.json",
            links,
            lambda old=old, fitrows=fitrows: weights_only(old, fitrows),
        )
        family = prior.cached(
            dest / "fits" / key / "family12.json",
            links | {"parent": parent["artifact_sha256"]},
            lambda p=parent["value"], r=fitrows, k=int(name): local.fit(p, r, k),
        )
        models[key] = {
            "original8": old,
            "weights12": weights["value"],
            "family12": family["value"],
            "parent8": old["reference"],
            "parent12": parent["value"],
        }
        manifests[key] = {
            "old": old_hash,
            "size": int(name),
            "fit12_ids": ids,
            "endpoints": {
                n: v["artifact_sha256"]
                for n, v in (
                    ("weights12", weights),
                    ("family12", family),
                    ("parent12", parent),
                )
            },
            "variances": {
                k: s**2 for k, s in old["reference"]["parent"]["scales"].items()
            },
        }
    locked = sealed_write(
        dest / "endpoints.json", {"plan": plan["artifact_sha256"], "folds": manifests}
    )
    events = {n: {} for n in arms}
    curves = {}
    for key, panel in panels.items():
        var = manifests[key]["variances"]
        for i in panel["assessment_ids"]:
            row = rows[i]

            def build(key=key, row=row):
                inputs = prior.seq.forecast_inputs(row)
                return {
                    n: {
                        k: y.tolist()
                        for k, y in (
                            prior.seq.predict(ep, inputs)
                            if n.startswith("parent")
                            else local.predict(ep, inputs)
                        ).items()
                    }
                    for n, ep in models[key].items()
                }

            curve = prior.cached(
                dest / "curves" / (i + ".json"),
                {"endpoints": locked["artifact_sha256"], "event": i},
                build,
            )
            curves[i] = curve["artifact_sha256"]
            for n in arms:
                events[n][i] = study.measure(row, curve["value"][n], var)
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "endpoints": locked["artifact_sha256"],
            "curves": curves,
            "panels": manifests,
            "events": events,
            "metrics": {n: score_groups(v, rows) for n, v in events.items()},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output)
    print(
        {
            n: {g: round(v["nmse"], 5) for g, v in groups.items()}
            for n, groups in result["metrics"].items()
        }
    )
