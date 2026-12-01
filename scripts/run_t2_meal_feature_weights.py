"""Matched training-fold control for shape-based fitting of an unchanged equation."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import fit_t2_meal_feature_weights as weights
from scripts import refit_t2_selected_meal_models as previous
from scripts import run_t2_compact_meal as measure

DEFAULT = previous.DEFAULT.parent / "t2-meal-feature-fit-20261201"


def forecast(model: dict, row: dict) -> dict:
    """Expose only supplied histories and the initial targets to the forecaster."""
    inputs = previous.prior.seq.forecast_inputs(row)
    return previous.local.predict(model, inputs)


def failures(events: dict) -> dict:
    """Count each failed feature once, including the complete prominent peak list."""
    counts = dict.fromkeys(
        ("timing", "rise", "endpoint", "late_change", "peak_list"), 0
    )
    for event in events.values():
        if event["meal_count"]:
            for k in counts:
                ok = (
                    event["all_prominent_peaks"]
                    if k == "peak_list"
                    else event["checks"].get(k, True)
                )
                counts[k] += int(not ok)
    return counts


def options(diagnostics: list[dict]) -> list[str]:
    """Nominate objectives from errors seen during fitting and selection."""
    peak = any(any(d[k] for k in ("timing", "rise", "peak_list")) for d in diagnostics)
    late = any(any(d[k] for k in ("endpoint", "late_change")) for d in diagnostics)
    return [
        "baseline",
        *(["peak"] if peak else []),
        *(["late"] if late else []),
        *(["both"] if peak and late else []),
    ]


def score(model, rows, variances):
    events = {
        r["trajectory_id"]: measure.measure(r, forecast(model, r), variances)
        for r in rows
    }
    return measure.aggregate(events) | {"failures": failures(events)}


def select(fits: dict, selections: dict) -> str:
    """Prefer complete selection meals, then fewer failed checks, then lower NMSE."""

    def rank(name):
        data = selections[name]
        return (
            -len(data["complete_with_peaks"]),
            sum(data["failures"].values()),
            data["nmse"],
            name != "baseline",
            name,
        )

    eligible = [
        name
        for name in selections
        if all(
            report[name]["target_nmse"][k]
            <= 1.10 * report["baseline"]["target_nmse"][k] + 1e-12
            for k in weights.audit.TARGETS
            for report in (fits, selections)
        )
    ]
    return min(eligible, key=rank)


def run(dest: Path, *, prepare_only: bool = False) -> dict:
    rows = previous.prior.base.load_rows()
    roles = previous.prior.panels(set(rows))
    source = sealed_read(previous.DEFAULT / "plan.json")
    endpoints = sealed_read(previous.DEFAULT / "endpoints.json")
    if (
        source["training"] != content_sha256(rows)
        or source["panels"] != roles
        or endpoints["plan"] != source["artifact_sha256"]
    ):
        raise ValueError("Changed public training events or selected endpoints")
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-feature-weight-control-1",
            "panels": roles,
            "training": source["training"],
            "endpoints": endpoints["artifact_sha256"],
            "code": {
                p.name: previous.prior.seq.metrics.prior._hash(p)
                for p in (
                    Path(__file__),
                    Path(weights.__file__),
                    Path(previous.local.__file__),
                    Path(measure.__file__),
                )
            },
            "rule": (
                "Choose the objective on four selection events. Allow at most 10% "
                "relative NMSE growth per target on fit and selection. Refit the "
                "chosen objective on 12 events."
            ),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    models, choices, vars_by_fold = {}, {}, {}
    for fold, panel in roles.items():
        base = endpoints["folds"][fold]
        eight = sealed_read(
            previous.capacity.DEFAULT / "fits" / fold / f"{base['size']}.json"
        )
        twelve = sealed_read(previous.DEFAULT / "fits" / fold / "family12.json")
        ids = previous.refit_ids(panel)
        if (
            eight["artifact_sha256"] != base["old"]
            or twelve["artifact_sha256"] != base["endpoints"]["family12"]
            or sorted(eight["value"]["fit_ids"]) != sorted(panel["fit_ids"])
            or sorted(twelve["value"]["fit_ids"]) != ids
        ):
            raise ValueError("Mismatched model or training schedule")
        v = base["variances"]
        fitrows, selrows = (
            [rows[i] for i in panel[r + "_ids"]] for r in ("fit", "selection")
        )
        links = {
            "plan": plan["artifact_sha256"],
            "eight": eight["artifact_sha256"],
            "twelve": twelve["artifact_sha256"],
        }

        def choose(fitrows=fitrows, selrows=selrows, model=eight["value"], v=v):
            fit = {"baseline": score(model, fitrows, v)}
            selection = {"baseline": score(model, selrows, v)}
            for name in options(
                [fit["baseline"]["failures"], selection["baseline"]["failures"]]
            )[1:]:
                trial = weights.fit(model, fitrows, name)
                fit[name], selection[name] = (
                    score(trial, r, v) for r in (fitrows, selrows)
                )
            return {
                "selected": select(fit, selection),
                "fit": fit,
                "selection": selection,
            }

        choice = previous.prior.cached(dest / "choices" / f"{fold}.json", links, choose)
        name = choice["value"]["selected"]

        def refit(name=name, ep=twelve["value"], ids=ids):
            return (
                ep
                if name == "baseline"
                else weights.fit(ep, [rows[i] for i in ids], name)
            )

        selected = previous.prior.cached(
            dest / "fits" / f"{fold}.json",
            links | {"choice": choice["artifact_sha256"]},
            refit,
        )
        choices[fold] = {
            "choice": choice["artifact_sha256"],
            "refit": selected["artifact_sha256"],
            "selected": name,
        }
        models[fold] = {"baseline": twelve["value"], "reweighted": selected["value"]}
        vars_by_fold[fold] = v
    lock = sealed_write(
        dest / "choices.json", {"plan": plan["artifact_sha256"], "folds": choices}
    )
    if prepare_only:
        return lock
    events, curves = {"baseline": {}, "reweighted": {}}, {}
    for fold, panel in roles.items():
        for i in panel["assessment_ids"]:

            def simulate(fold=fold, i=i):
                return {
                    name: {k: a.tolist() for k, a in forecast(ep, rows[i]).items()}
                    for name, ep in models[fold].items()
                }

            record = previous.prior.cached(
                dest / "curves" / f"{i}.json",
                {"choices": lock["artifact_sha256"], "fold": fold, "event": i},
                simulate,
            )
            curves[i] = record["artifact_sha256"]
            for name, p in record["value"].items():
                events[name][i] = measure.measure(rows[i], p, vars_by_fold[fold])
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "folds": choices,
            "curves": curves,
            "events": events,
            "metrics": {a: previous.score_groups(ev, rows) for a, ev in events.items()},
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    with _lock(args.output):
        out = run(args.output, prepare_only=args.prepare_only)
    print({k: v["selected"] for k, v in out["folds"].items()})
