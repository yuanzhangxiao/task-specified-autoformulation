"""Fit immediate and delayed effects of one input feature to a measured reversal."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import quiet_memory_fit
from autoformalism.research import witness_memory_product as solver
from autoformalism.research import witness_path_capacity as capacity
from scripts import audit_witness_contrast_curve as curve_audit
from scripts import run_witness_nonlinear as previous

prior = previous.prior
check = previous.check
digest = previous.digest
GUIDED_FRACTION = 0.5


def predict(model: dict, event: dict, target: str) -> np.ndarray:
    """Forecast from the recorded initial target and supplied inputs."""
    if "quadratic_memory" in model:
        return solver.forecast(model, **prior.fixed.pilot.inputs(event, target))
    return previous.predict(model, event, target)


def _panel(model, events, target, scale):
    curves, details = {}, {}
    for event in events:
        key = event["id"]
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                pred = predict(model, event, target)
                score = prior.fixed.shapes.measure_shape(
                    event["time"], event["targets"][target], pred, scale
                )
            curves[key] = pred
            details[key] = {k: score[k] for k in ("features", "nmse")}
        except prior.fixed.FIT_ERRORS as exc:
            details[key] = {"error": str(exc)}
    if any("error" in d for d in details.values()):
        return {"events": details, "status": "forecast_failure"}, curves
    return {
        "events": details,
        "mean_nmse": fmean(v["nmse"] for v in details.values()),
    }, curves


def _source_checkpoint(path, upstream):
    saved = sealed_read(path)
    check(saved["upstream"] == upstream, f"Wrong lineage for {path.name}")
    return saved["result"]


def _score_cell(family, effort, cell, f, target, scale, parent_panel, turns, quiet):
    model = cell["model"]
    score, forecasts = _panel(model, f, target, scale)
    check(
        "mean_nmse" in score
        and np.isclose(score["mean_nmse"], cell["train_nmse"], rtol=1e-11, atol=1e-14),
        "Saved fitting loss differs from ODE replay",
    )
    check(
        not turns or previous.trial.constraints.audit_turns(turns, forecasts)["passed"],
        "Fitting turn replay failed",
    )
    check(
        quiet_memory_fit.audit_quiet(quiet, forecasts)["passed"],
        "Fitting quiet-event replay failed",
    )
    failed = [
        (e, k)
        for e, r in score["events"].items()
        for k, v in r["features"].items()
        if v is False
    ]
    lost = sorted(
        [e, k] for e, k in failed if parent_panel["events"][e]["features"][k] is True
    )
    row = {
        "model": model,
        "family": family,
        "start": "incumbent",
        "kind": "lag",
        "cost": effort,
        "turns_reproduced": True,
        "fitting": score,
        "rate": [cell["feedback"], cell["decay"]],
        "failed": len(failed),
        "lost": len(lost),
        "lost_features": lost,
    }
    row["fitting_disposition"] = previous.base._fitting_exclusion(
        row, parent_panel, True
    )
    return row, forecasts


def _anchors(rows):
    """Use the best previously passing affine-memory rate using fitting data alone."""
    qualified = [
        i
        for i, row in rows.items()
        if row["fitting_disposition"] == "evaluate_selection"
    ]
    return sorted(
        qualified, key=lambda i: (rows[i]["failed"], rows[i]["fitting"]["mean_nmse"], i)
    )


def _source(source, upstream, name, data):
    """Replay strictly fitting-only artifacts of the preceding experiment."""
    folder = source / name
    record = sealed_read(folder / "fitting.json")
    check(
        record["plan"] == upstream["artifact_sha256"], "Archived fitting plan differs"
    )
    group = record["group"]
    f = [data[k] for k in group["events"]]
    structure = upstream["structure"]
    target = structure["target"]
    key = digest([structure, f, upstream["artifact_sha256"]])
    pilot = _source_checkpoint(folder / "pilot.json", key)
    rates = pilot["rates"]
    check(
        rates == group["rates"] and len({tuple(p) for p in rates}) == len(rates),
        "Archived rates differ",
    )
    scale = float(np.std(np.concatenate([e["targets"][target] for e in f])))
    check(group["scale"] == scale, "Fitting scale differs")
    parent = pilot["parent"]
    panel, forecasts = _panel(parent, f, target, scale)
    turns, quiet = group["turns"], group["quiet"]
    base = {
        "family": "parent",
        "start": "incumbent",
        "kind": "retain",
        "cost": 0,
        "model": parent,
        "fitting": panel,
        "turns_reproduced": not turns
        or previous.trial.constraints.audit_turns(turns, forecasts)["passed"],
    }

    def cells(n, term):
        label = f"memory_{n}"
        identity = digest([key, label, rates, term, turns, quiet])
        values = _source_checkpoint(folder / f"{label}.json", identity)
        check(
            [[v["feedback"], v["decay"]] for v in values] == rates,
            "Rate sequence differs",
        )
        return values

    return record, f, rates, base, cells


def _direction_bounds(witnesses, extremal):
    """Require half the measured excursion in each observed direction."""
    bounds = []
    for w, details in zip(witnesses, extremal, strict=True):
        for point in details:
            v = point["observed"]
            check(v != 0, "Requested a bound at zero")
            bounds.append(
                {
                    "weights": w["weights"],
                    "index": point["index"],
                    "sign": 1 if v > 0 else -1,
                    "minimum_change": abs(v) * GUIDED_FRACTION,
                }
            )
    return bounds


def _fit_group(root, source, upstream, plan, name, data, replay):
    rec, f, rates, parent, cells = _source(source, upstream, name, data)
    group = rec["group"]
    target, driver = upstream["structure"]["target"], upstream["structure"]["driver"]
    turns, quiet, scale = group["turns"], group["quiet"], group["scale"]
    names = sorted(f[0]["supplied"])
    proposed = previous.nomination.nominate_terms(f, target, names)
    check(proposed == group["nomination"], "Fitting nomination differs")
    affine = cells(0, None)
    rows = {"parent": parent}
    controls = {}
    for i, cell in enumerate(affine):
        if "model" in cell:
            row, _ = _score_cell(
                "memory", 3, cell, f, target, scale, parent["fitting"], turns, quiet
            )
            rows[f"memory/{i:03}"] = controls[i] = row
    anchors = _anchors(controls)
    check(
        len(anchors) == group["families"]["memory_0"]["advanced"],
        "Affine screening differs",
    )
    anchor = anchors[0] if anchors else 0
    order = [anchor, *(i for i in range(len(rates)) if i != anchor)]
    a, d = rates[anchor]
    keyed = {r["id"]: r for r in f}
    witnesses, extrema, triggers = [], [], []
    for w in proposed["witnesses"]:
        audit = curve_audit.witness_audit(
            keyed, target, [c["term"] for c in proposed["candidates"]], w, a
        )
        triggers.append(audit)
        if (audit["all_terms_any_rate_per_observation_floor"] or 0) <= 0:
            continue
        points = audit["contrast_extrema"]
        if points[0]["observed"] < 0 < points[1]["observed"]:
            time = keyed[next(iter(w["weights"]))]["time"]
            extrema.append([{"index": time.index(p["time"]), **p} for p in points])
            witnesses.append(w)
    bounds = _direction_bounds(witnesses, extrema)
    terms = proposed["nominated"] if bounds else []
    contrasts = [capacity.prepare_contrast(f, target, w) for w in witnesses]

    def reversal(model):
        prediction = {e["id"]: predict(model, e, target) for e in f}
        return [capacity.realized(c, prediction) for c in contrasts]

    for r in rows.values():
        r["reversal"] = reversal(r["model"]) if contrasts else []
    mem_ids = [f"memory/{i:03}" for i in order]
    menus = {"scalar": [], "memory": mem_ids}
    families = {
        "memory": {
            "route": "memory",
            "term": None,
            "grid_cells": len(rates),
            "solver_calls": 0,
            "verified": len(controls),
            "advanced": len(anchors),
            "reversed": sum(_reversed(r) for r in controls.values()),
            "statuses": dict(Counter(c["status"] for c in affine)),
            "fitting_dispositions": dict(
                Counter(r["fitting_disposition"] for r in controls.values())
            ),
        }
    }
    allocation = previous._schedule(len(rates), len(terms))
    problem = solver.prepare(parent["model"], f, turns, quiet, driver=driver)

    def checkpoint(label, inputs, compute):
        if replay and not (root / name / f"{label}.json").exists():
            raise ValueError(f"Missing fit receipt {label}")
        identity = digest([plan["artifact_sha256"], rec["artifact_sha256"], inputs])
        return prior.fixed.pilot.checkpoint(root / name, label, identity, compute)

    def audit_capacity():
        return [
            {
                "term": term,
                "witness_index": j,
                "result": capacity.capacity_audit(f, target, term, w, a, d),
            }
            for term in terms
            for j, w in enumerate(witnesses)
        ]

    audits = (
        checkpoint("capacity", [a, d, terms, witnesses], audit_capacity)
        if terms
        else []
    )
    for route in ("direct", "both", "guided"):
        menu = []
        for j, (term, slots) in enumerate(zip(terms, allocation, strict=True), 1):
            idx = [order[i] for i in slots]
            family = f"{route}_{j}"
            if route == "direct":
                saved = cells(j, term)
                values = [saved[i] for i in idx]
            else:
                limits = bounds if route == "guided" else []

                def fit(ids=idx, product=term, direction=limits):
                    return [
                        solver.fit_cell(
                            problem,
                            *rates[i],
                            product,
                            route="both",
                            contrast_bounds=direction,
                        )
                        for i in ids
                    ]

                values = checkpoint(family, [route, term, idx, limits], fit)
            verified = advanced = reversed_count = 0
            for i, cell in zip(idx, values, strict=True):
                key = f"{family}/{i:03}"
                menu.append(key)
                check(
                    [cell["feedback"], cell["decay"]] == rates[i], "Cell rates differ"
                )
                if "model" not in cell:
                    continue
                row, forecasts = _score_cell(
                    family,
                    4 + int(route != "direct"),
                    cell,
                    f,
                    target,
                    scale,
                    parent["fitting"],
                    turns,
                    quiet,
                )
                row["reversal"] = [capacity.realized(c, forecasts) for c in contrasts]
                if route == "guided":
                    for verdict, points in zip(row["reversal"], extrema, strict=True):
                        check(
                            verdict["reversal_reproduced"]
                            and all(
                                np.sign(p["observed"]) * v["predicted"]
                                >= abs(p["observed"]) * GUIDED_FRACTION - 1e-9
                                for p, v in zip(points, verdict["extrema"], strict=True)
                            ),
                            "Guided original forecast missed its signed constraint",
                        )
                rows[key] = row
                verified += 1
                advanced += int(row["fitting_disposition"] == "evaluate_selection")
                reversed_count += int(_reversed(row))
            families[family] = {
                "term": term,
                "route": route,
                "indices": idx,
                "verified": verified,
                "advanced": advanced,
                "reversed": reversed_count,
                "grid_cells": len(idx),
                "solver_calls": len(idx) if route != "direct" else 0,
                "statuses": dict(Counter(c["status"] for c in values)),
                "fitting_dispositions": dict(
                    Counter(
                        r["fitting_disposition"]
                        for r in rows.values()
                        if r["family"] == family
                    )
                ),
            }
        menus[route] = menu if terms else mem_ids
    return (
        {
            "events": group["events"],
            "nomination": proposed,
            "witnesses": witnesses,
            "capacity": audits,
            "direction_bounds": bounds,
            "triggers": triggers,
            "anchor": {
                "index": anchor,
                "feedback": a,
                "decay": d,
                "qualifying_indices": anchors,
            },
            "families": families,
            "rates": rates,
            "quiet": quiet,
            "turns": turns,
            "scale": scale,
            "source_receipt": rec["artifact_sha256"],
            "common_pilot_nfev": group["common_pilot_nfev"],
        },
        rows,
        menus,
    )


def _reversed(row):
    return bool(row["reversal"]) and all(
        v["reversal_reproduced"] for v in row["reversal"]
    )


def _choose(group, rows, menus, selection, target):
    """Score eligible fits and retain a fitting-only diagnostic for each family."""
    active = {
        k
        for k, r in rows.items()
        if r.get("fitting_disposition") == "evaluate_selection"
    }
    examples = {"parent": "parent"}
    for family in group["families"]:
        keys = [k for k in rows if rows[k]["family"] == family]
        if keys:
            examples[family] = min(keys, key=lambda k: previous._rank(k, rows))
    scored = {
        k: rows[k]
        | {"selection": _panel(rows[k]["model"], selection, target, group["scale"])[0]}
        for k in sorted(active | set(examples.values()))
    }
    policies = {}
    for p, ids in menus.items():
        ids_to_score = sorted(active.intersection(ids))
        result = prior.selection_policy.select_forecasts(
            {k: scored[k] for k in ["parent", *ids_to_score]}, ["incumbent"]
        )
        policies[p] = {
            k: result[k]
            for k in ("selected", "reason", "strict", "eligible_improvements")
        }
        policies[p].update(cells=len(ids), advanced=len(ids_to_score))
    keep = set(examples.values()) | {
        p["selected"] for p in policies.values() if p["selected"]
    }
    return {
        "policies": policies,
        "examples": examples,
        "rows": {k: scored[k] for k in sorted(keep)},
    }


def experiment(root: Path, public: Path, source: Path, *, replay: bool = False) -> dict:
    """Fit and rotate on public training data using fitting-only upstream receipts."""

    def record(name, value):
        if replay and not (root / name).exists():
            raise ValueError(f"Missing receipt {name}")
        return sealed_write(root / name, value)

    upstream = sealed_read(source / "plan.json")
    check(upstream["protocol"] == "witness-nonlinear-1", "Unexpected source protocol")
    previous.trial.prior_replay._verify_inputs(
        public,
        {
            "versions": upstream["versions"],
            "inputs_and_code": upstream["public_inputs"],
        },
    )
    earlier_modules = (
        previous,
        previous.solver,
        previous.nomination,
        previous.witness,
        quiet_memory_fit,
        prior.extension.product,
        previous.trial.profile,
        previous.trial.constraints,
        prior.selection_policy,
        previous.base,
    )
    earlier_files = [Path(m.__file__) for m in earlier_modules]
    check(
        upstream["code"]
        == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in earlier_files},
        "Upstream fitting code differs",
    )
    code = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                solver,
                capacity,
                curve_audit,
                previous,
                previous.solver,
                previous.nomination,
            )
        ),
    ]
    plan = record(
        "plan.json",
        {
            "protocol": "witness-memory-paths-1",
            "source": upstream["artifact_sha256"],
            "public_train_sha256": upstream["public_inputs"]["train.json"],
            "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
            "policy": (
                "one inherited grid per active arm, fitting-only affine anchor first, "
                "balance slots across nominated terms and protect prior shapes"
            ),
            "guided_fraction": GUIDED_FRACTION,
            "panels": (
                "four rotations of sixteen training events, all choices sealed "
                "before confirmation"
            ),
        },
    )
    spec = read_seal(public / "specification.json")
    units, reason = prior.contract(spec, (public / "proposer_prompt.txt").read_text())
    info = {
        "task": spec.get("benchmark_id", public.name),
        "plan": plan["artifact_sha256"],
        "source": upstream["artifact_sha256"],
        "protocol": plan["protocol"],
        "structure": upstream["structure"],
    }
    if reason or upstream["structure"] is None:
        return record(
            "summary.json",
            info
            | {
                "status": "no_experiment",
                "reason": reason or "no_eligible_upstream_parent_driver",
            },
        )
    data = prior.fixed.pilot.load_rows(public, "train")
    ids = sorted(data)
    check(len(ids) == 16, "This rotation requires sixteen training events")
    target = upstream["structure"]["target"]
    groups, folds = {}, {}
    for parity, name in enumerate(("even", "odd")):
        check(
            sealed_read(source / name / "fitting.json")["group"]["events"]
            == ids[parity::2],
            "Fitting partition differs",
        )
        group, rows, menus = _fit_group(
            root, source, upstream, plan, name, data, replay
        )
        groups[name] = group
        record(
            name + "/fitting.json",
            {"plan": info["plan"], "group": group, "menus": menus},
        )
        for shift, suffix in enumerate(("a", "b")):
            sid, cid = (
                ids[1 - parity + 2 * shift :: 4],
                ids[1 - parity + 2 * (1 - shift) :: 4],
            )
            folds[name + "_" + suffix] = {
                "group": name,
                "events": {
                    "fitting": group["events"],
                    "selection": sid,
                    "confirmation": cid,
                },
                **_choose(group, rows, menus, [data[k] for k in sid], target),
            }
    choices = record("choice.json", {"plan": info["plan"], "folds": folds})
    for fold in folds.values():
        held = [data[k] for k in fold["events"]["confirmation"]]
        for row in fold["rows"].values():
            row["confirmation"] = _panel(
                row["model"], held, target, groups[fold["group"]]["scale"]
            )[0]
        for p in fold["policies"].values():
            p["confirmation"] = (
                fold["rows"][p["selected"]]["confirmation"] if p["selected"] else None
            )
    return record(
        "summary.json",
        info
        | {
            "status": "complete",
            "groups": groups,
            "folds": folds,
            "target": target,
            "unit": units[target],
            "choice": choices["artifact_sha256"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(args.root, args.public, args.source, replay=args.replay)
        if args.report:
            from scripts.report_witness_memory_paths import render

            render(args.root, args.public, result)
    print(json.dumps({k: result.get(k) for k in ("status", "task", "reason")}))


if __name__ == "__main__":
    main()
