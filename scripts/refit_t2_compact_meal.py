"""Refit each previously selected meal-response family on twelve training schedules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import refit_t2_selected_meal_models as earlier
from scripts import run_t2_compact_meal as study
from scripts import t2_compact_meal_response as compact

DEFAULT = study.DEFAULT.parent / "t2-compact-meal-refit12-20261201"


def refit(family: str, reference: dict, rows: list[dict]) -> dict:
    """Reselect terms and weights at the frozen capacity on twelve events."""
    if family == "parent":
        return reference
    if family == "guarded96":
        return compact.guard.fit(compact.local.fit(reference, rows, 96), rows)
    if family in study.NAMES:
        return compact.fit(reference, rows, int(family.removeprefix("compact")))
    raise ValueError(f"Unknown selected meal family {family}")


def family_count(family: str, model: dict) -> int:
    if family == "parent":
        return 0
    if family == "guarded96":
        return sum(
            len(model.get(k, ()))
            for k in ("alpha", "beta", "meal_infusion_coefficients")
        )
    if family in study.NAMES and model["coefficient_count"] == len(
        model["alpha"]
    ) + len(model["beta"]):
        return model["coefficient_count"]
    raise ValueError("Invalid family size")


def check_model(name: str, model: dict, ids: list[str]) -> None:
    reference = model if name == "parent" else model["reference"]
    source = reference["parent"]["fit_ids"]
    if sorted(source) != sorted(ids) or (
        name != "parent" and sorted(model["fit_ids"]) != sorted(ids)
    ):
        raise ValueError("Model was fitted to different schedules")


def chosen_model(root, guard_root, key, choice):
    name = choice["selected"]
    if name not in study.OPTIONS:
        raise ValueError("Unregistered family")
    if name == "guarded96":
        path = guard_root / "fits" / key / "guarded96.json"
        receipt = study.previous.previous.older(path, choice["identity"][name])
        model = receipt["value"]
    else:
        # The frozen parent is shared by every compact fit.
        n = study.NAMES[0] if name == "parent" else name
        path = root / "fits" / key / (n + ".json")
        receipt = study.previous.previous.older(path, choice["identity"][n])
        if receipt["inputs"]["plan"] != choice["plan"]:
            raise ValueError("Frozen compact fit has different dependencies")
        model = receipt["value"]
        if name == "parent":
            model = model["reference"]
    if content_sha256(model) != choice["endpoints"][name]:
        raise ValueError("Chosen endpoint differs from selection")
    check_model(name, model, choice["fit_ids"])
    return model


def aggregate_groups(rows, events):
    """Use identical event membership and scales for both paired forecasts."""
    groups = {n: {} for n in ("all", "meal_only", "infusion", "no_meal")}
    for i, ev in events.items():
        infused = np.any(rows[i]["inputs"][study.prior.base.INFUSION])
        group = (
            "infusion" if infused else ("meal_only" if ev["meal_count"] else "no_meal")
        )
        groups["all"][i] = groups[group][i] = ev
    return {
        n: study.aggregate(e) | {"event_count": len(e)} for n, e in groups.items() if e
    }


def run(
    dest: Path,
    root: Path = study.DEFAULT,
    parents: Path = earlier.DEFAULT,
    guard_root: Path = study.previous.DEFAULT,
) -> dict:
    """Freeze all four paired endpoints before any of the sixteen omitted forecasts."""
    rows = study.prior.base.load_rows()
    source, choices, parent_plan, parent_lock = (
        sealed_read(path)
        for path in (
            root / "plan.json",
            root / "choices.json",
            parents / "plan.json",
            parents / "endpoints.json",
        )
    )
    panels = study.prior.panels(set(rows))
    if (
        source["training"] != content_sha256(rows)
        or source["training"] != parent_plan["training"]
        or choices["plan"] != source["artifact_sha256"]
        or parent_lock["plan"] != parent_plan["artifact_sha256"]
        or parent_plan["panels"] != panels
        or any(source["panels"].get(k) != p for k, p in panels.items())
    ):
        raise ValueError("Change to sealed choices, training events, or roles")
    code = [
        Path(m.__file__)
        for m in (compact, compact.guard, compact.local, earlier, study)
    ]
    code.append(Path(__file__))
    arms = ("chosen8", "chosen12", "nominal12")
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-selected-compact-family-refit12-1",
            "training": source["training"],
            "compact_plan": source["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "parent_plan": parent_plan["artifact_sha256"],
            "parents": parent_lock["artifact_sha256"],
            "panels": panels,
            "rule": (
                "Primary chosen12 refits the effective family, retaining the parent "
                "when the compact correction was zero. Nominal12 refits the selected "
                "capacity including term selection. Both add the four selection events "
                "to fitting. Score using the frozen fit8 variances and tolerances."
            ),
            "code": {p.name: study.prior.seq.metrics.prior._hash(p) for p in code},
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    models, folds = {}, {}
    for key, panel in panels.items():
        choice = study.previous.previous.older(
            root / "decisions" / (key + ".json"), choices["folds"][key]
        )
        if choice["plan"] != source["artifact_sha256"] or any(
            choice[k] != v for k, v in panel.items()
        ):
            raise ValueError("Choice used a different training split")
        name = choice["selected"]
        chosen8 = chosen_model(root, guard_root, key, choice)
        ids = earlier.refit_ids(panel)
        prev = parent_lock["folds"][key]
        p = study.previous.previous.older(
            parents / "fits" / key / "parent12.json", prev["endpoints"]["parent12"]
        )
        if (
            prev["fit12_ids"] != ids
            or p["inputs"]["fit_ids"] != ids
            or p["inputs"]["plan"] != parent_plan["artifact_sha256"]
            or choice["variances"] != prev["variances"]
        ):
            raise ValueError(
                "Prior parent or scoring variances across fit cohorts changed"
            )
        parent = p["value"]
        check_model("parent", parent, ids)
        fitrows = [rows[i] for i in ids]
        rec = study.prior.cached(
            dest / "fits" / (key + ".json"),
            {
                "plan": plan["artifact_sha256"],
                "choice": choice["artifact_sha256"],
                "parent12": p["artifact_sha256"],
                "fit_ids": ids,
                "family": name,
            },
            lambda name=name, parent=parent, fitrows=fitrows: refit(
                name, parent, fitrows
            ),
        )
        nominal = rec["value"]
        check_model(name, nominal, ids)
        effective = "parent" if family_count(name, chosen8) == 0 else name
        endpoints = {
            "chosen8": (name, chosen8),
            "nominal12": (name, nominal),
            "chosen12": (effective, parent if effective == "parent" else nominal),
        }
        counts = {n: family_count(f, model) for n, (f, model) in endpoints.items()}
        if counts["chosen8"] != choice["complexity"][name]:
            raise ValueError("Changed eight-event complexity")
        models[key] = endpoints
        folds[key] = {
            "family": name,
            "effective": effective,
            "fit12_ids": ids,
            "counts": counts,
            "variances": choice["variances"],
            "choice": choice["artifact_sha256"],
            "chosen8": choice["endpoints"][name],
            "chosen12": p["artifact_sha256"]
            if effective == "parent"
            else rec["artifact_sha256"],
            "nominal12": rec["artifact_sha256"],
            "training_fit8_error_cap": choice["fit_cap"],
        }
    lock = sealed_write(
        dest / "endpoints.json", {"plan": plan["artifact_sha256"], "folds": folds}
    )
    curves, events = {}, {n: {} for n in arms}
    for key, panel in panels.items():
        for i in panel["assessment_ids"]:
            row = rows[i]
            curve = study.prior.cached(
                dest / "curves" / (i + ".json"),
                {"endpoints": lock["artifact_sha256"], "event": i},
                lambda row=row, key=key: {
                    n: {k: v.tolist() for k, v in study.predict(family, m, row).items()}
                    for n, (family, m) in models[key].items()
                },
            )
            curves[i] = curve["artifact_sha256"]
            for n in arms:
                events[n][i] = study.measure(
                    row, curve["value"][n], folds[key]["variances"]
                )
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "endpoints": lock["artifact_sha256"],
            "curves": curves,
            "folds": folds,
            "events": events,
            "metrics": {n: aggregate_groups(rows, e) for n, e in events.items()},
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=study.DEFAULT)
    parser.add_argument("--parents", type=Path, default=earlier.DEFAULT)
    parser.add_argument("--guard-source", type=Path, default=study.previous.DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.output, args.source, args.parents, args.guard_source)
    print(
        {
            n: {k: v["nmse"] for k, v in groups.items()}
            for n, groups in result["metrics"].items()
        }
    )
