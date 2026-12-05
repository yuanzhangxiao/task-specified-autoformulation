"""Fit one witness-nominated forcing term against matched scalar and memory controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from math import fsum
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_quadratic_fit as solver
from autoformalism.research import witness_term_nomination as nomination
from scripts import audit_training_superposition as witness
from scripts import run_memory_shape_shortlist as base
from scripts import run_quiet_turn_memory as previous

trial, prior = base.trial, base.prior
digest = base.digest
check = base._check
POLICIES = ("scalar", "memory", "ranked", "breadth", "audit")


def predict(model: dict, row: dict, target: str) -> np.ndarray:
    args = prior.fixed.pilot.inputs(row, target)
    if "input_centers" in model:
        return solver.forecast(model, **args)
    return prior.fixed.scalar.forecast(model, **args)


def _assess(model, rows, target, scale):
    scores = {}
    for row in rows:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                curve = predict(model, row, target)
                score = prior.fixed.shapes.measure_shape(
                    row["time"], row["targets"][target], curve, scale
                )
            scores[row["id"]] = {k: score[k] for k in ("features", "nmse")}
        except prior.fixed.FIT_ERRORS as exc:
            scores[row["id"]] = {"error": str(exc)}
    if any("error" in v for v in scores.values()):
        return {"events": scores, "status": "forecast_failure"}
    return {"events": scores, "mean_nmse": fmean(v["nmse"] for v in scores.values())}


def _witness_errors(model, records, rows, target):
    out = []
    for w in records:
        i = w["index"]
        predicted = fsum(
            float(Fraction(weight)) * float(predict(model, rows[k], target)[i])
            for k, weight in w["weights"].items()
        )
        observed = float(Fraction(w["weighted_output_residual"]))
        out.append(
            {
                "observed": observed,
                "predicted": predicted,
                "error": abs(observed - predicted),
                "time": w["time"],
            }
        )
    return out


def _structure(screen, roster):
    choices = {}
    for key in screen["survivors"]:
        family_id = key.rsplit("|joint|", 1)[0]
        family = screen["families"][family_id]
        start, driver = family["start"], family["driver"]
        action = roster["actions"][family_id]
        entry = roster["starts"][start]
        check(
            "minimum" in entry["roles"]
            and action["start"] == start
            and action["kind"] == "lag"
            and action["drivers"] == [driver],
            "Incompatible source roster and fitting screen",
        )
        model = entry["model"]
        support = tuple(
            sorted((t["kind"], tuple(t["channels"])) for t in model["terms"])
        )
        choices.setdefault((model["target"], support, driver), set()).add(start)
    if len(choices) != 1:
        return None
    (target, _, driver), starts = next(iter(choices.items()))
    start = min(starts)
    terms = roster["starts"][start]["model"]["terms"]
    return {
        "target": target,
        "support": [{k: t[k] for k in ("kind", "channels")} for t in terms],
        "driver": driver,
        "start": start,
        "equivalent_starts": sorted(starts),
    }


def _schedule(n_rates: int, n_terms: int) -> list[list[int]]:
    """Spend one common rate slot per candidate before increasing rate coverage."""
    if n_rates < 0 or n_terms < 0:
        raise ValueError("Negative grid or portfolio size")
    return [
        list(range(n_rates // n_terms + (i < n_rates % n_terms)))
        for i in range(n_terms)
    ]


def _ordered_grid(feedback, decay, anchor):
    """Start at the fitting pilot and spread the remaining rates by rank distance."""
    grid = list(product(feedback, decay))
    positions = {
        pair: (i / max(1, len(feedback) - 1), j / max(1, len(decay) - 1))
        for (i, j), pair in zip(
            product(range(len(feedback)), range(len(decay))), grid, strict=True
        )
    }

    def distance(left, right):
        return sum(
            (a - b) ** 2 for a, b in zip(positions[left], positions[right], strict=True)
        )

    chosen = [anchor]
    remaining = set(grid) - {anchor}
    while remaining:
        next_pair = min(
            remaining, key=lambda p: (-min(distance(p, q) for q in chosen), p)
        )
        chosen.append(next_pair)
        remaining.remove(next_pair)
    return chosen


def _parent_and_grid(structure, f):
    target, driver = structure["target"], structure["driver"]
    proto = {"target": target, "terms": structure["support"], "equivalent_supports": 1}
    parent = prior.fixed.scalar.refit(proto, f, max_nfev=30)
    lag = prior.extension.fit(parent, f, kind="lag", drivers=(driver,), max_nfev=30)
    names = lag["names"]
    m, theta = prior.extension._structure(lag, names)
    events = prior.fixed.scalar._events(f, target, names)
    a, d = trial.profile._rate_grid(
        lag, dict(enumerate(events)), m, theta, trial.RATE_POINTS
    )
    anchor = (float(m[1] @ theta), lag["decay"])
    return {
        "parent": parent,
        "rates": [list(p) for p in _ordered_grid(a, d, anchor)],
        "feedback": a,
        "scalar_nfev": parent["optimizer_nfev"],
        "lag_nfev": lag["optimizer_nfev"],
    }


def _checked_fit(problem, rates, term):
    results = []
    for a, d in rates:
        endpoint = solver.fit_cell(problem, a, d, term)
        results.append({"feedback": a, "decay": d} | endpoint)
    return results


def _rank(key, table):
    row = table[key]
    return (
        row["fitting_disposition"] != "evaluate_selection",
        row["lost"],
        row["failed"],
        row["fitting"]["mean_nmse"],
        key,
    )


def _group(plan_id, group_dir, structure, data, fids, target, names, replay):
    """Use only the fitting observations to construct each family and fit its grid."""
    f = [data[k] for k in fids]
    scale = float(np.std(np.concatenate([r["targets"][target] for r in f])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Expected positive fitting variance")
    proposals = nomination.nominate_terms(f, target, names)

    def cached(label, identity, compute):
        if replay and not (group_dir / f"{label}.json").exists():
            raise ValueError(f"Missing fit receipt {label}")
        return prior.fixed.pilot.checkpoint(group_dir, label, identity, compute)

    inputs = digest([structure, f, plan_id])
    pilot = cached("pilot", inputs, lambda: _parent_and_grid(structure, f))
    parent = pilot["parent"]
    panel = _assess(parent, f, target, scale)
    check("mean_nmse" in panel, "Scalar fallback cannot be scored")
    trigger = prior.turns.constant_input_turns(
        f,
        target,
        supplied_names=names,
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=0.5
        * scale
        * prior.fixed.shapes.SHAPE_POLICY["absolute_floor_training_sd"],
    )
    turns = trial.constraints.turn_constraints(f, target, trigger)
    quiet = previous.solver.quiet_constraints(f, target, panel, scale)
    proc = {}
    for form, driver in (("scalar", None), ("memory", structure["driver"])):
        proc[form] = solver.prepare(parent, f, turns, quiet, driver=driver)
    term_specs = [None, *proposals["nominated"]]
    models = {
        "parent": {
            "start": "incumbent",
            "kind": "retain",
            "cost": 0,
            "family": "parent",
            "model": parent,
            "fitting": panel,
            "turns_reproduced": not turns
            or trial.constraints.audit_turns(
                turns, {r["id"]: predict(parent, r, target) for r in f}
            )["passed"],
        }
    }
    families = {}
    for form, problem in proc.items():
        for n, term in enumerate(term_specs):
            key = f"{form}_{n}"
            rates = (
                pilot["rates"]
                if form == "memory"
                else [(a, None) for a in pilot["feedback"]]
            )
            info = {
                "term": term,
                "driver": structure["driver"] if form == "memory" else None,
                "grid_cells": len(rates),
            }
            if form == "scalar" and turns:
                # On each held-input interval, even a static input product is constant.
                families[key] = info | {
                    "solver_calls": 0,
                    "verified": 0,
                    "advanced": 0,
                    "statuses": {"scalar_cannot_turn_on_hold": len(rates)},
                }
                continue
            sig = digest([inputs, key, rates, term, turns, quiet])
            cells = cached(
                key, sig, lambda p=problem, rs=rates, t=term: _checked_fit(p, rs, t)
            )
            check(len(cells) == len(rates), "Incomplete rate ledger")
            counts = Counter()
            advanced = 0
            verified = 0
            for i, (rate, cell) in enumerate(zip(rates, cells, strict=True)):
                check(
                    tuple(rate) == (cell["feedback"], cell["decay"]),
                    "Rate order changed",
                )
                counts[cell["status"]] += 1
                if "model" not in cell:
                    continue
                model = cell["model"]
                curves = {r["id"]: predict(model, r, target) for r in f}
                check(
                    not turns or trial.constraints.audit_turns(turns, curves)["passed"],
                    "Turn check differs on replay",
                )
                check(
                    previous.solver.audit_quiet(quiet, curves)["passed"],
                    "Quiet check differs on replay",
                )
                scores = _assess(model, f, target, scale)
                check(
                    np.isclose(
                        scores["mean_nmse"], cell["train_nmse"], rtol=1e-12, atol=0
                    ),
                    "Fitting loss differs",
                )
                features = {
                    (e, k)
                    for e, v in scores["events"].items()
                    for k, b in v["features"].items()
                    if b is False
                }
                lost = sum(
                    panel["events"][e]["features"][k] is True for e, k in features
                )
                row = {
                    "model": model,
                    "fitting": scores,
                    "family": key,
                    "index": i,
                    "rate": list(rate),
                    "cost": (3 if form == "memory" else 0) + int(term is not None),
                    "kind": ("lag" if form == "memory" else "scalar"),
                    "start": "incumbent",
                    "turns_reproduced": True,
                }
                reason = base._fitting_exclusion(row, panel, True)
                models[f"{key}/{i:03}"] = row | {
                    "failed": len(features),
                    "lost": lost,
                    "fitting_disposition": reason,
                }
                verified += 1
                advanced += int(reason == "evaluate_selection")
            families[key] = info | {
                "solver_calls": len(rates),
                "verified": verified,
                "advanced": advanced,
                "statuses": dict(counts),
            }
    return {
        "events": fids,
        "scale": scale,
        "quiet": quiet,
        "turns": turns,
        "nomination": proposals,
        "families": families,
        "rates": pilot["rates"],
        "common_pilot_nfev": [pilot["scalar_nfev"], pilot["lag_nfev"]],
    }, models


def _menus(group):
    families = group["families"]

    def grid(family):
        return [f"{family}/{i:03}" for i in range(families[family]["grid_cells"])]

    count = len(group["nomination"]["nominated"])
    mem = grid("memory_0")
    scalar = grid("scalar_0")
    ranked = grid("memory_1") if count else mem
    allocation = _schedule(len(mem), count)
    breadth = (
        [
            f"memory_{j}/{i:03}"
            for j, indices in enumerate(allocation, 1)
            for i in indices
        ]
        if count
        else mem
    )
    return {
        "scalar": scalar,
        "memory": mem,
        "ranked": ranked,
        "breadth": breadth,
        "audit": [k for fam in families for k in grid(fam)],
    }, allocation


def _fold(menus, group, models, selection, target):
    """Lock every selection decision before any confirmation metrics are computed."""
    advanced = {
        k
        for k, r in models.items()
        if r.get("fitting_disposition") == "evaluate_selection"
    }
    # F-only representatives also get diagnostic S/C scores regardless of eligibility.
    examples = {}
    for fam in group["families"]:
        keys = [k for k, r in models.items() if r["family"] == fam]
        if keys:
            examples[fam] = min(keys, key=lambda k: _rank(k, models))
    for name, ids in menus.items():
        keys = set(ids) & models.keys()
        if keys:
            examples["policy_" + name] = min(keys, key=lambda k: _rank(k, models))
    score_ids = {"parent", *advanced, *examples.values()}
    scores = {
        k: models[k]
        | {"selection": _assess(models[k]["model"], selection, target, group["scale"])}
        for k in sorted(score_ids)
    }

    def decide(ids):
        active = sorted(set(ids) & advanced)
        decision = prior.selection_policy.select_forecasts(
            {k: scores[k] for k in ["parent", *active]}, ["incumbent"]
        )
        return {
            "selected": decision["selected"],
            "reason": decision["reason"],
            "improvements": decision["eligible_improvements"],
            "strict": decision["strict"],
            "cells": len(ids),
            "advanced": len(active),
        }

    policies = {k: decide(menus[k]) for k in POLICIES}
    outcomes = {}
    for family, fr in group["families"].items():
        ids = [f"{family}/{i:03}" for i in range(fr["grid_cells"])]
        outcomes[family] = {"decision": decide(ids), "diagnostic": examples.get(family)}
    display = {"Scalar parent": "parent"}
    for label, key in (
        ("Memory control", "policy_memory"),
        ("Nonlinear example", "policy_breadth"),
    ):
        if key in examples and (
            key != "policy_breadth" or group["nomination"]["nominated"]
        ):
            display[label] = examples[key]
    if winner := policies["breadth"]["selected"]:
        display["Returned by breadth"] = winner
    keep = {
        *display.values(),
        *examples.values(),
        *(p["selected"] for p in policies.values()),
        *(p["decision"]["selected"] for p in outcomes.values()),
    } - {None}
    return {
        "policies": policies,
        "family_results": outcomes,
        "display": display,
        "rows": {k: scores[k] for k in sorted(keep)},
    }


def experiment(
    root: Path, public: Path, source: Path, upstream: Path, *, replay: bool = False
) -> dict:
    """Compare witness-directed one-term revisions using public training events."""

    def seal(name, record):
        if replay and not (root / name).exists():
            raise ValueError(f"Missing sealed receipt {name}")
        return sealed_write(root / name, record)

    old = sealed_read(upstream / "plan.json")
    trial.prior_replay._verify_inputs(public, old)
    roster = sealed_read(upstream / "roster.json")
    check(roster["plan"] == old["artifact_sha256"], "Different scalar parent roster")
    previous_plan = sealed_read(source / "plan.json")
    screen = sealed_read(source / "fitting-screen.json")
    check(
        previous_plan["protocol"] == "quiet-turn-memory-1"
        and screen["plan"] == previous_plan["artifact_sha256"],
        "Different source fitting screen",
    )
    spec = read_seal(public / "specification.json")
    units, reason = prior.contract(spec, (public / "proposer_prompt.txt").read_text())
    structure = _structure(screen, roster["roster"])
    modules = (
        solver,
        nomination,
        witness,
        previous.solver,
        prior.extension.product,
        trial.profile,
        trial.constraints,
        prior.selection_policy,
        base,
    )
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    plan = seal(
        "plan.json",
        {
            "protocol": "witness-nonlinear-1",
            "source": screen["artifact_sha256"],
            "roster": roster["artifact_sha256"],
            "structure": structure,
            "versions": old["versions"],
            "public_inputs": old["inputs_and_code"],
            "code": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "policy": "shared pilots, matched rate budgets and full audit",
            "rotations": "fit each parity, swap the selection and confirmation panels",
        },
    )
    info = {
        "plan": plan["artifact_sha256"],
        "task": spec.get("benchmark_id", public.name),
        "structure": structure,
        "protocol": plan["protocol"],
    }
    if reason or structure is None:
        return seal(
            "summary.json",
            info
            | {
                "status": "no_experiment",
                "reason": reason
                or "requires_one_previously_eligible_parent_and_memory_driver",
            },
        )
    data = prior.fixed.pilot.load_rows(public, "train")
    ids = sorted(data)
    target = structure["target"]
    names = sorted(spec["external_inputs"])
    check(
        len(ids) == 16 and spec["targets"] == [target] and structure["driver"] in names,
        "Wrong public task",
    )
    groups, folds = {}, {}
    for parity, g in enumerate(("even", "odd")):
        fids = ids[parity::2]
        group, models = _group(
            plan["artifact_sha256"],
            root / g,
            structure,
            data,
            fids,
            target,
            names,
            replay,
        )
        menus, allocation = _menus(group)
        groups[g] = group | {"breadth_rate_indices": allocation}
        prefix = seal(g + "/fitting.json", {"plan": info["plan"], "group": groups[g]})
        for shift, suffix in enumerate(("a", "b")):
            sid = ids[1 - parity + 2 * shift :: 4]
            cid = ids[1 - parity + 2 * (1 - shift) :: 4]
            entry = _fold(menus, group, models, [data[k] for k in sid], target)
            folds[f"{g}_{suffix}"] = {
                "group": g,
                "events": {"fitting": fids, "selection": sid, "confirmation": cid},
                **entry,
            }
        check(prefix["group"]["events"] == fids, "Panel mismatch")
    choice = seal("choice.json", {"plan": info["plan"], "folds": folds})
    for fold in folds.values():
        group = groups[fold["group"]]
        held = [data[k] for k in fold["events"]["confirmation"]]
        for row in fold["rows"].values():
            row["confirmation"] = _assess(row["model"], held, target, group["scale"])
            row["witness"] = _witness_errors(
                row["model"], group["nomination"]["witnesses"], data, target
            )
        for p in fold["policies"].values():
            p["confirmation"] = (
                fold["rows"][p["selected"]]["confirmation"] if p["selected"] else None
            )
    result = seal(
        "summary.json",
        info
        | {
            "status": "complete",
            "target": target,
            "unit": units[target],
            "groups": groups,
            "folds": folds,
            "choice": choice["artifact_sha256"],
        },
    )
    if replay:
        sealed_write(
            root / "replay.json",
            {
                "summary": result["artifact_sha256"],
                "optimizer_calls": 0,
                "status": "verified",
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "source", "upstream"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(
            args.root, args.public, args.source, args.upstream, replay=args.replay
        )
        if args.report:
            from scripts.report_witness_nonlinear import render

            render(args.root, args.public, result)
    print(
        json.dumps({k: result.get(k) for k in ("status", "task", "reason")}, indent=2)
    )


if __name__ == "__main__":
    main()
