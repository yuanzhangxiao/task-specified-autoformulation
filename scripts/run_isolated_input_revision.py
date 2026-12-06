"""Test one fitting-nominated input forcing edit against the same unedited ODE rates."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import isolated_input_nomination as nomination
from autoformalism.research import witness_input_revision as edit
from scripts import run_continuous_range_profile as previous

local, protected = previous.local, previous.protected
paths, prior = local.paths, local.prior


def forecast(model: dict, row: dict, target: str) -> np.ndarray:
    """Forecast a previously fitted model or a new input revision from public inputs."""
    if "added_input_product" in model:
        return edit.forecast(model, **paths.prior.fixed.pilot.inputs(row, target))
    return paths.predict(model, row, target)


def panel(model, events, target, scale):
    """Use the existing shape and NMSE assessments with the edited ODE rollout."""
    if "added_input_product" not in model:
        return paths._panel(model, events, target, scale)
    details, curves = {}, {}
    for row in events:
        key = row["id"]
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                y = forecast(model, row, target)
                score = paths.prior.fixed.shapes.measure_shape(
                    row["time"], row["targets"][target], y, scale
                )
            details[key] = {k: score[k] for k in ("features", "nmse")}
            curves[key] = y
        except paths.prior.fixed.FIT_ERRORS as exc:
            details[key] = {"error": str(exc)}
    if any("error" in v for v in details.values()):
        return {"events": details, "status": "forecast_failure"}, curves
    return {
        "events": details,
        "mean_nmse": fmean(v["nmse"] for v in details.values()),
    }, curves


def _fitting_score(result, group, contrasts, parent, events, target, cost):
    """Replay all fitting protections, including both signs of the held contrast."""
    info = {"status": result["status"], "eligible": False}
    if "model" not in result:
        return info, None
    measured, curves = panel(result["model"], events, target, group["scale"])
    local.check(
        "mean_nmse" in measured
        and np.isclose(
            measured["mean_nmse"], result["train_nmse"], rtol=1e-11, atol=1e-14
        ),
        "Independent fitting forecast differs from solver",
    )
    local.check(
        all(
            result[k]["passed"]
            for k in ("range_audit", "endpoint_audit", "contrast_audit")
        )
        and paths.quiet_memory_fit.audit_quiet(group["quiet"], curves)["passed"]
        and (
            not group["turns"]
            or paths.previous.trial.constraints.audit_turns(group["turns"], curves)[
                "passed"
            ]
        ),
        "Fitting protections were lost on replay",
    )
    extrema = [
        x for c in contrasts for x in paths.capacity.realized(c, curves)["extrema"]
    ]
    realized = min(x["predicted"] / x["observed"] for x in extrema)
    local.check(realized > 0, "Fitted reversal has a wrong sign")
    row = {
        "model": result["model"],
        "start": "incumbent",
        "kind": "lag",
        "cost": cost,
        "fitting": measured,
        "turns_reproduced": True,
    }
    state = paths.previous.base._fitting_exclusion(row, parent["fitting"], True)
    return info | {
        "eligible": state == "evaluate_selection",
        "reason": state,
        "fit_nmse": measured["mean_nmse"],
        "realized": realized,
        "extrema": extrema,
        "lost": sorted(
            [key, feature]
            for key, obs in measured["events"].items()
            for feature, value in obs["features"].items()
            if value is False
            and parent["fitting"]["events"][key]["features"][feature] is True
        ),
    }, row


def _old_schedule(folder, plan, design, pairs, ranges, endpoints, bounds, score):
    """Rebuild the adaptive rate schedule exclusively from fitting receipts."""
    run_key = paths.digest([plan["artifact_sha256"], ranges, endpoints, bounds])
    cache = {}
    available = {}

    def read(pair):
        if pair not in cache:
            key = paths.digest(list(pair))
            receipt = sealed_read(folder / "fits" / f"{key}.json")
            local.check(
                receipt["upstream"] == paths.digest([run_key, pair]),
                "Wrong prior rate fit",
            )
            info, row = score(receipt["result"])
            cache[pair] = info | {"id": key}
            if row and info["eligible"]:
                available[key] = row["model"]
        return cache[pair]

    traces, _ = previous.optimize(pairs, design, read)
    trace = traces["continuous"]
    passing = [r for r in trace if r["eligible"]]
    anchor = min(passing, key=lambda r: (r["fit_nmse"], r["id"]), default=None)
    return trace, anchor, available[anchor["id"]] if anchor else None


def choose(parent, candidates, selection, target, scale):
    """Apply the same protected selection policy, retaining the scalar fallback."""
    rows = {
        k: r | {"selection": panel(r["model"], selection, target, scale)[0]}
        for k, r in ({"parent": parent} | candidates).items()
    }
    decision = paths.prior.selection_policy.select_forecasts(rows, ["incumbent"])
    key = decision["selected"]
    eligible = (set(decision["strict"]) | set(decision["eligible_improvements"])) - {
        "parent"
    }
    return {
        "selected": key,
        "reason": decision["reason"],
        "eligible_revisions": sorted(eligible),
        "selected_model": rows[key]["model"] if key else None,
        "selection_nmse": rows[key]["selection"]["mean_nmse"] if key else None,
        "diagnostics": decision["diagnostics"],
    }


def _arms(root, roster, trace, problem, term, selected, protections, score, replay):
    """Match the controls' exact fixed-rate trials and fit the one larger equation."""
    summaries, passing = {}, {}
    for arm, cost in (("control", 5), ("revision", 6)):
        rows, info, seen = {}, {}, {}
        for visit in trace:
            rate_id, pair = visit["id"], visit["rates"]
            if rate_id in seen:
                continue
            identity = paths.digest([roster["artifact_sha256"], arm, pair])

            def calculate(pair=pair, arm=arm):
                if arm == "control":
                    return protected.fit_cell(problem, *pair, term, **protections)
                return edit.fit_cell(
                    problem, *pair, term, selected, route="direct", **protections
                )

            result = local._checkpoint(
                root / "fits" / arm / rate_id, identity, replay, calculate
            )
            key = arm + "/" + rate_id
            assessed, row = score(result, cost)
            if arm == "control":
                local.check(
                    visit["eligible"] == assessed["eligible"]
                    and visit["status"] == assessed["status"]
                    and visit.get("fit_nmse") == assessed.get("fit_nmse"),
                    "Matched no-edit fit differs from earlier profile",
                )
            info[key] = assessed | {"rates": pair}
            seen[rate_id] = key
            if assessed["eligible"]:
                rows[key] = row
        summaries[arm] = {
            "requests": len(trace),
            "distinct_rates": len(seen),
            "verified": sum("fit_nmse" in v for v in info.values()),
            "eligible": len(rows),
            "statuses": dict(Counter(v["status"] for v in info.values())),
            "best_eligible": min(
                rows, key=lambda k: (info[k]["fit_nmse"], k), default=None
            ),
            "outcomes": info,
        }
        passing[arm] = rows
    return summaries, passing


def experiment(root, public, history, source, reference, continuous, *, replay=False):
    """Nominate on fitting events and freeze both choices before confirmation."""
    if replay:
        sealed_read(root / "summary.json")
    ancestor, upstream = prior._verify_sources(public, history, source)
    profile = sealed_read(continuous / "plan.json")
    group_name = profile["group"]
    local.check(group_name in {"even", "odd"}, "Unknown source rotation")
    old = sealed_read(reference / "plan.json")
    stored = sealed_read(source / group_name / "fitting.json")
    roster = sealed_read(reference / group_name / "roster.json")
    search = sealed_read(reference / group_name / "search.json")
    local.check(
        old["protocol"] == "local-endpoint-rate-search-1"
        and old["source"] == ancestor["artifact_sha256"]
        and stored["plan"] == ancestor["artifact_sha256"]
        and roster["plan"] == old["artifact_sha256"]
        and roster["source"] == stored["artifact_sha256"]
        and search["roster"] == roster["artifact_sha256"]
        and profile["protocol"] == "continuous-protected-rate-pilot-1"
        and profile["source"] == search["artifact_sha256"]
        and profile["fitting"] == stored["artifact_sha256"]
        and profile["train_sha256"]
        == old["train_sha256"]
        == ancestor["public_train_sha256"]
        and profile["code"] == local._code(protected, local, previous),
        "Mismatched fitting, rate or packet provenance",
    )
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "isolated-input-revision-1",
            "profile": profile["artifact_sha256"],
            "train_sha256": profile["train_sha256"],
            "group": group_name,
            "code": local._code(nomination, edit, protected, previous)
            | {Path(__file__).name: prior._hash(Path(__file__))},
            "fraction": profile["fraction"],
            "extra_gains": 1,
            "route": "direct",
            "rate_schedule": "same continuous visits as unedited fitting-only profile",
            "selection": "scalar and old fits, with or without edited fits",
        },
    )
    grid = roster["grid"]
    design = (
        previous.rate_design(grid, search["outcomes"], previous.PER_START)
        if grid
        else None
    )
    local.check(
        design == profile["design"] and profile["fraction"] == previous.FRACTION,
        "Wrong previous fitting design",
    )
    if design is None:
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "status": "no_fitting_starts"},
        )

    data = paths.prior.fixed.pilot.load_rows(public, "train")
    target, driver = (upstream["structure"][k] for k in ("target", "driver"))
    group = stored["group"]
    rec, fitting, rates, parent, _ = paths._source(history, upstream, group_name, data)
    parity = {"even": 0, "odd": 1}[group_name]
    ids = sorted(data)
    local.check(
        len(ids) == 16
        and group["events"] == ids[parity::2] == [row["id"] for row in fitting]
        and group["events"] == roster["events"]
        and group["source_receipt"] == rec["artifact_sha256"]
        and rates == group["rates"],
        "Wrong fitting events or ancestor",
    )
    term = group["nomination"]["nominated"][grid["term_index"]]
    local.check(term["inputs"] == grid["term"], "Previous input product differs")
    problem = paths.solver.prepare(
        parent["model"], fitting, group["turns"], group["quiet"], driver=driver
    )
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    endpoints = local.ep.endpoint_constraints(problem, parent["fitting"])
    local.check(
        endpoints == roster["obligations"], "Previous endpoint constraints differ"
    )
    ranges = protected.range_constraints(problem, parent["fitting"])
    bounds = prior.signed_bounds(contrasts, target, profile["fraction"])

    def score(result, cost=5):
        return _fitting_score(result, group, contrasts, parent, fitting, target, cost)

    trace, anchor, model = _old_schedule(
        continuous, profile, design, grid["pairs"], ranges, endpoints, bounds, score
    )
    if anchor is None:
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "status": "no_passing_fit"},
        )
    nomination_result = nomination.nominate(
        problem, model, parent["model"], *anchor["rates"], term
    )
    frozen = sealed_write(
        root / "fitting-roster.json",
        {
            "plan": plan["artifact_sha256"],
            "fitting_events": group["events"],
            "incumbent": anchor,
            "old_term": term,
            "nomination": nomination_result,
            "visits": [r["rates"] for r in trace],
            "controls": {
                "endpoints": endpoints,
                "ranges": ranges,
                "contrast_bounds": bounds,
            },
        },
    )
    addition = nomination_result["selected"]
    if not addition:
        return sealed_write(
            root / "summary.json",
            {
                "plan": plan["artifact_sha256"],
                "roster": frozen["artifact_sha256"],
                "status": "no_edit_nominated",
            },
        )
    results, passing = _arms(
        root, frozen, trace, problem, term, addition, frozen["controls"], score, replay
    )
    evidence = sealed_write(
        root / "fitting.json",
        {
            "roster": frozen["artifact_sha256"],
            "arms": results,
            "scalar": parent["model"],
            "group": group_name,
            "target": target,
            "scale": group["scale"],
        },
    )
    folds = {}
    for shift, name in enumerate(("a", "b")):
        sel, conf = (
            ids[1 - parity + 2 * shift :: 4],
            ids[1 - parity + 2 * (1 - shift) :: 4],
        )
        selection = [data[k] for k in sel]
        folds[name] = {
            "events": {
                "fitting": group["events"],
                "selection": sel,
                "confirmation": conf,
            }
        }
        for arm, menu in (
            ("control", passing["control"]),
            ("expanded", passing["control"] | passing["revision"]),
        ):
            folds[name][arm] = choose(parent, menu, selection, target, group["scale"])
    choice = sealed_write(
        root / "choice.json",
        {
            "plan": plan["artifact_sha256"],
            "fitting": evidence["artifact_sha256"],
            "folds": folds,
        },
    )
    for fold in folds.values():
        for arm in ("control", "expanded"):
            selected = fold[arm]["selected_model"]
            fold[arm]["confirmation_nmse"] = (
                panel(
                    selected,
                    [data[k] for k in fold["events"]["confirmation"]],
                    target,
                    group["scale"],
                )[0].get("mean_nmse")
                if selected
                else None
            )
    return sealed_write(
        root / "summary.json",
        {
            "status": "complete",
            "plan": plan["artifact_sha256"],
            "roster": frozen["artifact_sha256"],
            "fitting": evidence["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "target": target,
            "scale": group["scale"],
            "selected_term": addition,
            "anchor": anchor,
            "arms": results,
            "folds": folds,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "public", "history", "source", "reference", "continuous"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(**vars(args))
    print(json.dumps({"status": result["status"], "choice": result.get("choice")}))


if __name__ == "__main__":
    main()
