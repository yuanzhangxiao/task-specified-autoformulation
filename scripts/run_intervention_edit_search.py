"""Rank one-gain edits on fitting interventions and compare protected CSTR forecasts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import intervention_edit_rank as ranker
from autoformalism.research import intervention_input_routes as routes
from scripts import run_isolated_input_revision as old

paths, check = old.paths, old.local.check
BUDGET = 36
MAX_EDITS = 3


def spread_rates(visits, anchor, count):
    """Start at the incumbent, then maximize distance to the nearest chosen rate."""
    raw = np.asarray(visits, dtype=float)
    if (
        raw.ndim != 2
        or raw.shape[1] != 2
        or not np.isfinite(raw).all()
        or np.any(raw[:, 0] >= 0)
        or np.any(raw[:, 1] <= 0)
        or len({tuple(p) for p in visits}) != len(visits)
        or not 0 < count <= len(visits)
        or list(anchor) not in visits
    ):
        raise ValueError(
            "Expected distinct stable rate pairs, a known anchor and a feasible count"
        )
    x = np.log(np.abs(raw))
    span = np.ptp(x, axis=0)
    x = (x - x.min(axis=0)) / np.where(span > 0, span, 1)
    chosen = [visits.index(list(anchor))]
    while len(chosen) < count:
        distances = ((x[:, None] - x[chosen]) ** 2).sum(axis=2).min(axis=1)
        distances[chosen] = -1
        chosen.append(int(distances.argmax()))
    return [visits[i] for i in chosen]


def allocate(ranking, visits, anchor):
    """Allocate equal matched rate pairs to the first three eligible new edits."""
    edits = []
    seen = set()
    for row in ranking["candidates"]:
        key = (tuple(row["term"]["inputs"]), row["route"])
        if row["eligible"] and not row["previously_tested"] and key not in seen:
            edits.append({k: row[k] for k in ("rank", "term", "route")})
            seen.add(key)
        if len(edits) == MAX_EDITS:
            break
    pairs = spread_rates(visits, anchor, BUDGET // len(edits)) if edits else []
    return edits, pairs


def panel(model, events, target, scale):
    """Replay the original features for a model including an increment."""
    if model.get("added_input_product", {}).get("route") != "increment":
        return old.panel(model, events, target, scale)
    details, curves = {}, {}
    for e in events:
        key = e["id"]
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                y = routes.forecast(model, **paths.prior.fixed.pilot.inputs(e, target))
                score = paths.prior.fixed.shapes.measure_shape(
                    e["time"], e["targets"][target], y, scale
                )
            details[key] = {k: score[k] for k in ("features", "nmse")}
            curves[key] = y
        except paths.prior.fixed.FIT_ERRORS as exc:
            details[key] = {"error": str(exc)}
    if len(curves) != len(events):
        return {"events": details, "status": "forecast_failure"}, curves
    return {
        "events": details,
        "mean_nmse": fmean(v["nmse"] for v in details.values()),
    }, curves


def score(result, group, contrasts, parent, fitting, target, cost):
    """Apply unchanged fitting admission and shape/quiet/turn checks to every route."""
    if (
        result.get("model", {}).get("added_input_product", {}).get("route")
        != "increment"
    ):
        return old._fitting_score(
            result, group, contrasts, parent, fitting, target, cost
        )
    model = result["model"]
    measured, curves = panel(model, fitting, target, group["scale"])
    check(
        np.isclose(measured["mean_nmse"], result["train_nmse"], rtol=1e-11, atol=1e-14)
        and all(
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
        "Increment forecast failed independent fitting replay",
    )
    extrema = [
        x for c in contrasts for x in paths.capacity.realized(c, curves)["extrema"]
    ]
    realized = min(x["predicted"] / x["observed"] for x in extrema)
    check(realized > 0, "Increment reversed a fitting contrast")
    row = {
        "model": model,
        "start": "incumbent",
        "kind": "lag",
        "cost": cost,
        "fitting": measured,
        "turns_reproduced": True,
    }
    state = paths.previous.base._fitting_exclusion(row, parent["fitting"], True)
    lost = sorted(
        [k, f]
        for k, s in measured["events"].items()
        for f, v in s["features"].items()
        if v is False and parent["fitting"]["events"][k]["features"][f] is True
    )
    return {
        "status": result["status"],
        "eligible": state == "evaluate_selection",
        "reason": state,
        "fit_nmse": measured["mean_nmse"],
        "realized": realized,
        "extrema": extrema,
        "lost": lost,
    }, row


def choose(rows, keys):
    """Apply the original policy and expose diagnoses for every offered candidate."""
    menu = {key: rows[key] for key in sorted({"parent", *keys})}
    decision = paths.prior.selection_policy.select_forecasts(menu, ["incumbent"])
    key = decision["selected"]
    return {
        k: decision[k]
        for k in (
            "selected",
            "reason",
            "strict",
            "eligible_improvements",
            "diagnostics",
        )
    } | {
        "eligible_revisions": sorted(
            (set(decision["strict"]) | set(decision["eligible_improvements"]))
            - {"parent"}
        ),
        "selection_nmse": rows[key]["selection"].get("mean_nmse"),
    }


def archived_fit(root, roster, arm, pair):
    """Verify the archived fit against the fitting-only plan."""
    rid = paths.digest(pair)
    receipt = sealed_read(root / "fits" / arm / (rid + ".json"))
    check(
        receipt["upstream"] == paths.digest([roster["artifact_sha256"], arm, pair]),
        "Wrong archived matched fit",
    )
    return receipt["result"]


def experiment(root, public, history, source, reference, *, replay=False):
    """Seal the roster, fits and both selections before scoring confirmation."""

    def freeze(name, value):
        path = root / (name + ".json")
        if replay and not path.is_file():
            raise ValueError(f"Missing replay artifact {path}")
        return sealed_write(path, value)

    ancestor, upstream = old.prior._verify_sources(public, history, source)
    original = sealed_read(reference / "plan.json")
    roster = sealed_read(reference / "fitting-roster.json")
    prior_fits = sealed_read(reference / "fitting.json")
    group_name = original["group"]
    stored = sealed_read(source / group_name / "fitting.json")
    check(
        original["protocol"] == "isolated-input-revision-1"
        and original["train_sha256"] == ancestor["public_train_sha256"]
        and original["code"]
        == old.local._code(old.nomination, old.edit, old.protected, old.previous, old)
        and roster["plan"] == original["artifact_sha256"]
        and prior_fits["roster"] == roster["artifact_sha256"]
        and stored["plan"] == ancestor["artifact_sha256"],
        "Fitting source or implementation differs",
    )
    plan = freeze(
        "plan",
        {
            "protocol": "intervention-ranked-one-gain-1",
            "train_sha256": original["train_sha256"],
            "source": stored["artifact_sha256"],
            "reference": prior_fits["artifact_sha256"],
            "code": old.local._code(ranker, routes)
            | {Path(__file__).name: old.prior._hash(Path(__file__))},
            "budget": BUDGET,
            "maximum_new_edits": MAX_EDITS,
            "schedule": "Anchor first, then maximin log rates, ties by visit.",
            "gates": "Original protections. Retain scalar and qualified old fits.",
        },
    )
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    target, driver = (upstream["structure"][k] for k in ("target", "driver"))
    group = stored["group"]
    rec, fitting, rates, parent, _ = paths._source(history, upstream, group_name, data)
    parity = {"even": 0, "odd": 1}[group_name]
    ids = sorted(data)
    check(
        len(ids) == 16
        and group["events"] == roster["fitting_events"] == ids[parity::2]
        and group["source_receipt"] == rec["artifact_sha256"]
        and rates == group["rates"]
        and prior_fits["scalar"] == parent["model"],
        "Fitting group changed",
    )
    problem = paths.solver.prepare(
        parent["model"], fitting, group["turns"], group["quiet"], driver=driver
    )
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    protections = {
        "endpoints": old.local.ep.endpoint_constraints(problem, parent["fitting"]),
        "ranges": old.protected.range_constraints(problem, parent["fitting"]),
        "contrast_bounds": old.prior.signed_bounds(
            contrasts, target, original["fraction"]
        ),
    }
    terms, incumbent, visits = roster["old_term"], roster["incumbent"], roster["visits"]
    check(
        protections == roster["controls"]
        and len(visits) == BUDGET
        and prior_fits["arms"]["control"]["best_eligible"]
        == "control/" + incumbent["id"],
        "Changed reference budget or protections",
    )
    old_edit = roster["nomination"]["selected"]
    focus = set(old_edit["inputs"])
    check(len(focus) == 1, "Prior diagnosis must isolate a single supplied signal")
    focus = next(iter(focus))
    baseline = archived_fit(reference, roster, "control", incumbent["rates"])["model"]
    ranking = ranker.rank_edits(
        problem,
        baseline,
        *incumbent["rates"],
        terms,
        target_input=focus,
        previous_addition=old_edit | {"route": "direct"},
    )
    edits, pairs = allocate(ranking, visits, incumbent["rates"])
    frozen = freeze(
        "fitting-roster",
        {
            "plan": plan["artifact_sha256"],
            "fitting_events": group["events"],
            "target": target,
            "focus": focus,
            "incumbent": incumbent,
            "ranking": ranking,
            "edits": edits,
            "pairs": pairs,
            "requests": len(edits) * len(pairs),
        },
    )

    def assess(result, cost):
        return score(result, group, contrasts, parent, fitting, target, cost)

    outcomes, passing = {}, {}
    for arm in ("control", "revision"):
        for pair in visits:
            key = arm + "/" + paths.digest(pair)
            result = archived_fit(reference, roster, arm, pair)
            info, row = assess(result, 5 if arm == "control" else 6)
            check(
                info | {"rates": pair} == prior_fits["arms"][arm]["outcomes"][key],
                "Archived fitting replay differs",
            )
            outcomes[key] = info | {"rates": pair}
            if row:
                outcomes[key]["fitting_events"] = row["fitting"]["events"]
            if info["eligible"]:
                passing[key] = row
    for i, edit in enumerate(edits, 1):
        arm = f"edit-{i}"
        for pair in pairs:
            key = arm + "/" + paths.digest(pair)
            identity = paths.digest([frozen["artifact_sha256"], key, pair, edit])
            result = old.local._checkpoint(
                root / "fits" / key,
                identity,
                replay,
                lambda p=pair, e=edit: routes.fit_cell(
                    problem, *p, terms, e["term"], route=e["route"], **protections
                ),
            )
            info, row = assess(result, 6)
            outcomes[key] = info | {"rates": pair}
            if row:
                outcomes[key]["fitting_events"] = row["fitting"]["events"]
            if info["eligible"]:
                passing[key] = row

    selected_ids = {paths.digest(p) for p in pairs}
    controls = {k for k in passing if k.startswith("control/")}
    last = {k for k in passing if k.startswith("revision/")}
    new = set(passing) - controls - last
    arms = ["control", "revision"] + [f"edit-{i}" for i in range(1, len(edits) + 1)]
    summary = {}
    for arm in arms:
        keys = [k for k in outcomes if k.startswith(arm + "/")]
        eligible = [k for k in keys if k in passing]
        summary[arm] = {
            "requests": len(keys),
            "statuses": dict(Counter(outcomes[k]["status"] for k in keys)),
            "verified": sum("fit_nmse" in outcomes[k] for k in keys),
            "eligible": len(eligible),
            "best_eligible": min(
                eligible, key=lambda k: (outcomes[k]["fit_nmse"], k), default=None
            ),
            "matched_eligible": sum(k.split("/")[1] in selected_ids for k in eligible),
        }
    evidence = freeze(
        "fitting",
        {
            "roster": frozen["artifact_sha256"],
            "outcomes": outcomes,
            "arms": summary,
            "scalar": parent["model"],
            "scalar_fitting": parent["fitting"],
            "scale": group["scale"],
        },
    )
    menus = {
        "control": controls,
        "previous": controls | last,
        "ranked": controls | new,
        "expanded": set(passing),
        "matched_control": {k for k in controls if k.split("/")[1] in selected_ids},
        "matched_previous": {
            k for k in controls | last if k.split("/")[1] in selected_ids
        },
    }
    menus["matched_ranked"] = menus["matched_control"] | new
    fixed = {
        "parent",
        *(v["best_eligible"] for v in summary.values() if v["best_eligible"]),
    }
    models = {"parent": parent} | passing
    folds = {}
    for shift, name in enumerate(("a", "b")):
        sel, conf = (
            ids[1 - parity + 2 * shift :: 4],
            ids[1 - parity + 2 * (1 - shift) :: 4],
        )
        rows = {
            k: r
            | {
                "selection": panel(
                    r["model"], [data[e] for e in sel], target, group["scale"]
                )[0]
            }
            for k, r in models.items()
        }
        folds[name] = {
            "selection": sel,
            "confirmation": conf,
            "menus": {m: choose(rows, keys) for m, keys in menus.items()},
            "fixed_comparisons": {k: rows[k]["selection"] for k in sorted(fixed)},
        }
    choice = freeze("choice", {"fitting": evidence["artifact_sha256"], "folds": folds})
    confirmations = {}
    for name, fold in folds.items():
        compare = fixed | {m["selected"] for m in fold["menus"].values()}
        confirmations[name] = {
            k: panel(
                models[k]["model"],
                [data[e] for e in fold["confirmation"]],
                target,
                group["scale"],
            )[0]
            for k in sorted(compare)
        }
    return freeze(
        "summary",
        {
            "status": "complete" if edits else "no_supported_new_edit",
            "plan": plan["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "fitting": evidence["artifact_sha256"],
            "roster": frozen["artifact_sha256"],
            "arms": summary,
            "requests": frozen["requests"],
            "folds": folds,
            "confirmation": confirmations,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "history", "source", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(**vars(args))
    print(
        json.dumps(
            {k: result[k] for k in ("status", "requests", "arms", "artifact_sha256")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
