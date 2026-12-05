"""Measure the protected reversal a small scalar-plus-memory family can reproduce."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import contrast_nmse_screen as screen
from autoformalism.research import witness_fraction_ceiling as ceiling
from scripts import audit_memory_path_rates as rates_audit
from scripts import run_witness_memory_paths as paths

# Include the former half-amplitude policy and much smaller interventions on the fit.
FRACTIONS = (
    0.0,
    1 / 1024,
    1 / 256,
    1 / 64,
    1 / 32,
    1 / 16,
    1 / 8,
    1 / 4,
    1 / 2,
    3 / 4,
    1.0,
)
LIMIT = paths.prior.fixed.NMSE_LIMIT


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_sources(public, history, source):
    """Verify the training packet, numerical environment and fitting lineage."""
    upstream = sealed_read(history / "plan.json")
    old = sealed_read(source / "plan.json")
    paths.check(
        upstream["protocol"] == "witness-nonlinear-1"
        and old["protocol"] == "witness-memory-paths-1"
        and old["source"] == upstream["artifact_sha256"]
        and old["public_train_sha256"] == upstream["public_inputs"]["train.json"],
        "Incompatible fitting lineage",
    )
    paths.previous.trial.prior_replay._verify_inputs(
        public,
        {
            "versions": upstream["versions"],
            "inputs_and_code": upstream["public_inputs"],
        },
    )
    for p, modules in (
        (
            old,
            (
                paths,
                paths.solver,
                paths.capacity,
                paths.curve_audit,
                paths.previous,
                paths.previous.solver,
                paths.previous.nomination,
            ),
        ),
        (
            upstream,
            (
                paths.previous,
                paths.previous.solver,
                paths.previous.nomination,
                paths.previous.witness,
                paths.quiet_memory_fit,
                paths.prior.extension.product,
                paths.previous.trial.profile,
                paths.previous.trial.constraints,
                paths.prior.selection_policy,
                paths.previous.base,
            ),
        ),
    ):
        files = [Path(m.__file__) for m in modules]
        paths.check(
            p["code"] == {f.name: _hash(f) for f in files}, "Fitting code differs"
        )
    return old, upstream


def signed_bounds(contrasts, target, fraction):
    """Use the exact observed magnitude rounded down to a representable constraint."""
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Expected a fraction in [0, 1]")
    if fraction == 0:
        return []
    bounds = []
    for c in contrasts:
        for index in c.extrema:
            value = sum(
                w * Fraction(float(c.rows[k]["targets"][target][index]))
                for k, w in c.weights.items()
            )
            exact = abs(value) * Fraction(fraction)
            limit = float(exact)
            if Fraction(limit) > exact:
                limit = float(np.nextafter(limit, 0))
            bounds.append(
                {
                    "weights": {k: str(w) for k, w in c.weights.items()},
                    "index": index,
                    "sign": 1 if value > 0 else -1,
                    "minimum_change": limit,
                }
            )
    return bounds


def _series(task):
    """Complete only the requested cells; reuse each identity-checked fit on resume."""
    root, identity, term, pair, problem, trials, replay = task
    results = {}
    for key, idx, bounds in trials:
        p = root / key
        if replay and not p.with_suffix(".json").exists():
            raise ValueError(f"Missing fit receipt {key}")
        result = paths.prior.fixed.pilot.checkpoint(
            p.parent,
            p.name,
            paths.digest([identity, term, pair, bounds]),
            lambda b=bounds: paths.solver.fit_cell(
                problem, *pair, term, route="both", contrast_bounds=b
            ),
        )
        results[key] = (idx, result)
    return results


def _features(rows, group, target, fits, terms, contrasts, parent):
    scored, outcomes = {}, {}
    for key, (fraction, fit) in fits.items():
        outcome = {"status": fit["status"]}
        outcomes[key] = outcome
        if "model" not in fit:
            continue
        term = terms[int(key.split("/")[0])]
        row, preds = paths._score_cell(
            "both",
            5,
            fit,
            rows,
            target,
            group["scale"],
            parent["fitting"],
            group["turns"],
            group["quiet"],
        )
        verdicts = [paths.capacity.realized(c, preds) for c in contrasts]
        extrema = [p for v in verdicts for p in v["extrema"]]
        realized = min(p["predicted"] / p["observed"] for p in extrema)
        reversed_ = all(v["reversal_reproduced"] for v in verdicts)
        if fraction > 0:
            paths.check(
                reversed_ and fit["contrast_audit"]["passed"], "Signed replay failed"
            )
        eligible = row["fitting_disposition"] == "evaluate_selection"
        info = {
            "id": key,
            "model": row["model"],
            "inputs": term["inputs"],
            "fraction": fraction,
            "realized": realized,
            "fit_nmse": row["fitting"]["mean_nmse"],
            "extrema": extrema,
            "lost_features": row["lost_features"],
            "reversed": reversed_,
            "eligible": eligible,
        }
        scored[key] = (row, info)
        outcome.update({k: v for k, v in info.items() if k != "model"})
    return scored, outcomes


def _choose(parent, candidates, selection, target, scale):
    """Apply the prior gate to the fitting survivors on disjoint selection events."""
    rows = {
        key: row
        | {"selection": paths._panel(row["model"], selection, target, scale)[0]}
        for key, row in ({"parent": parent} | candidates).items()
    }
    decision = paths.prior.selection_policy.select_forecasts(rows, ["incumbent"])
    key = decision["selected"]
    return {
        "selected": key,
        "reason": decision["reason"],
        "eligible_revisions": sorted(
            (set(decision["strict"]) | set(decision["eligible_improvements"]))
            - {"parent"}
        ),
        "selected_model": rows[key]["model"] if key else None,
        "selection_nmse": rows[key]["selection"]["mean_nmse"] if key else None,
    }


def refinement_fractions(coarse, passing, subdivisions=8):
    """Inspect equally spaced interiors of every passing-to-failing coarse interval."""
    return [
        left + (right - left) * k / subdivisions
        for left, right in pairwise(coarse)
        if left in passing and right not in passing
        for k in range(1, subdivisions)
    ]


def _execute(tasks, workers):
    if workers == 1 or not tasks:
        parts = list(map(_series, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_series, tasks))
    return {k: v for part in parts for k, v in part.items()}


def _fit_wave(table, fractions, output, identity, problem, contrasts, target, replay):
    """Screen the registered wave before fitting. Return excluded jobs separately."""
    live_tasks, excluded_tasks, proofs = [], [], {}
    bounds = {f: signed_bounds(contrasts, target, f) for f in fractions}
    for j, ix, term, pair, profiles, ceilings in table:
        live, excluded = [], []
        for f in fractions:
            n, d = f.as_integer_ratio()
            key = f"{j:02}/{ix:03}/{n}-{d}"
            verdicts = [p.evaluate(f, nmse_limit=LIMIT) for p in profiles]
            knot_skip = any(v["prune"] for v in verdicts)
            ceiling_skip = any(
                v["status"] == "contrast_exceeds_nmse_for_every_fraction"
                or (
                    f > 0
                    and v["status"] == "certified_upper"
                    and f > v["upper_fraction"]
                )
                for v in ceilings
            )
            skip = knot_skip or ceiling_skip
            proofs[key] = {
                "fraction": f,
                "prune": skip,
                "witness_bounds": verdicts,
                "summed_knot_skip": knot_skip,
                "ceiling_skip": ceiling_skip,
            }
            (excluded if skip else live).append((key, f, bounds[f]))
        common = (output, identity, term, pair, problem)
        if live:
            live_tasks.append((*common, live, replay))
        if excluded:
            excluded_tasks.append((*common, excluded, replay))
    return live_tasks, excluded_tasks, proofs


def _rate_evidence(c, observed, polynomial, rates, event_count, scale):
    """Try two independent certificates on an already verified affine cancellation."""
    budget = (
        Fraction(LIMIT)
        * event_count
        * len(c.time)
        * Fraction(scale) ** 2
        * sum(w * w for w in c.weights.values())
    )
    try:
        x = paths.solver.response_columns(c.time, polynomial, *rates)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return screen.Screen(reason=str(exc)), {
            "status": "unresolved",
            "reason": str(exc),
        }
    profile = screen.prepare_screen(
        x,
        observed,
        c.extrema,
        weights=c.weights,
        fitting_event_count=event_count,
        fitting_scale=scale,
        exact_observations=True,
        affine_cancellation_verified=True,
    )
    try:
        cap = ceiling.fraction_ceiling(
            x, observed, c.extrema, budget, relative_slack=screen.FIT_MARGIN_SLACK
        )
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        cap = {"status": "unresolved", "reason": str(exc)}
    return profile, cap


def _evaluate_group(
    root,
    name,
    group,
    menus,
    parent,
    fitting,
    problem,
    affine,
    data,
    parity,
    plan,
    target,
    workers,
    replay,
    audit,
):
    terms = group["nomination"]["nominated"] if group["witnesses"] else []
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    observed = [
        [
            sum(
                w * Fraction(float(c.rows[k]["targets"][target][i]))
                for k, w in c.weights.items()
            )
            for i in range(len(c.time))
        ]
        for c in contrasts
    ]
    table, rate_bounds = [], []
    for j, term in enumerate(terms):
        polynomials = [
            rates_audit._polynomial(c, term, w)
            for c, w in zip(contrasts, group["witnesses"], strict=True)
        ]
        for ix in rates_audit.shared_slots(group, menus, term):
            pair = group["rates"][ix]
            profiles, upper = [], []
            for c, y, poly in zip(contrasts, observed, polynomials, strict=True):
                profile, cap = _rate_evidence(
                    c, y, poly, pair, len(fitting), group["scale"]
                )
                profiles.append(profile)
                upper.append(cap)
            rate_bounds.append(
                {
                    "inputs": term["inputs"],
                    "rate_index": ix,
                    "rates": pair,
                    "ceilings": upper,
                }
            )
            table.append((j, ix, term, pair, profiles, upper))

    fractions_to_test = list(FRACTIONS) if terms else []
    proofs, scored, outcomes, audit_tasks = {}, {}, {}, []
    wave = fractions_to_test.copy()
    for wave_name in ("coarse", "refinement"):
        normal, excluded, bounds = _fit_wave(
            table, wave, root / name / "fits", plan, problem, contrasts, target, replay
        )
        sealed_write(
            root / name / (wave_name + "-screens.json"),
            {"plan": plan, "fractions": wave, "screens": bounds},
        )
        fits = _execute(normal, workers)
        evaluated, records = _features(
            fitting, group, target, fits, terms, contrasts, parent
        )
        scored.update(evaluated)
        outcomes.update(records)
        proofs.update(bounds)
        audit_tasks.extend(excluded)
        if wave_name == "coarse":
            passing = {
                info["fraction"]
                for _, info in evaluated.values()
                if info["reversed"] and info["eligible"]
            }
            wave = refinement_fractions(fractions_to_test, passing)
            fractions_to_test.extend(wave)
    eligible = {k: row for k, (row, info) in scored.items() if info["eligible"]}
    candidates = {k: eligible[k] for k in eligible if scored[k][1]["reversed"]}
    if not contrasts:
        for i, fit in enumerate(affine()):
            if "model" in fit:
                row, _ = paths._score_cell(
                    "memory",
                    3,
                    fit,
                    fitting,
                    target,
                    group["scale"],
                    parent["fitting"],
                    group["turns"],
                    group["quiet"],
                )
                if row["fitting_disposition"] == "evaluate_selection":
                    candidates[f"memory/{i:03}"] = row
    ranked = sorted(
        (v[1] for v in scored.values() if v[1]["reversed"]),
        key=lambda v: (-v["realized"], len(v["lost_features"]), v["fit_nmse"], v["id"]),
    )
    best = next((v for v in ranked if v["eligible"]), None)
    closest = next((v for v in ranked if v["fit_nmse"] <= LIMIT), None)
    ids = sorted(data)
    folds = {}
    for shift, suffix in enumerate(("a", "b")):
        sid, cid = (
            ids[1 - parity + 2 * shift :: 4],
            ids[1 - parity + 2 * (1 - shift) :: 4],
        )
        selection = [data[k] for k in sid]
        folds[name + "_" + suffix] = _choose(
            parent, candidates, selection, target, group["scale"]
        ) | {
            "events": {
                "fitting": group["events"],
                "selection": sid,
                "confirmation": cid,
            }
        }
    reference = {}
    if audit:
        extra_fits = _execute(audit_tasks, workers)
        additional, reference = _features(
            fitting, group, target, extra_fits, terms, contrasts, parent
        )
        extra_eligible = {k: r for k, (r, s) in additional.items() if s["eligible"]}
        # Check prediction sets as well as the final choice on both selection panels.
        reference_candidates = candidates | {
            k: r for k, r in extra_eligible.items() if additional[k][1]["reversed"]
        }
        for fold in folds.values():
            selection = [data[k] for k in fold["events"]["selection"]]
            result = _choose(
                parent, reference_candidates, selection, target, group["scale"]
            )
            paths.check(
                all(fold[k] == v for k, v in result.items()),
                "Pruning changed selection",
            )
        paths.check(not extra_eligible, "Pruning excluded a fitting-eligible model")
        for k, (_, info) in additional.items():
            paths.check(info["fit_nmse"] > LIMIT, "Excluded fit met the NMSE limit")
            bound = max(
                (v["summed_nmse_lower_bound"] or 0) for v in proofs[k]["witness_bounds"]
            )
            paths.check(
                info["fit_nmse"] >= bound - 1e-8 * max(1, bound),
                "Forecast violates tabulated bound",
            )
        sealed_write(
            root / name / "exhaustive-audit.json",
            {
                "plan": plan,
                "additional_fits": reference,
                "eligible_ids_equal": True,
                "choices_equal": True,
            },
        )

    sealed_write(root / name / "search.json", {"plan": plan, "outcomes": outcomes})
    fractions = []
    for f in sorted(fractions_to_test):
        keys = [k for k, p in proofs.items() if p["fraction"] == f]
        fitted = [scored[k][1] for k in keys if k in scored]
        fractions.append(
            {
                "fraction": f,
                "cells": len(keys),
                "skipped": sum(proofs[k]["prune"] for k in keys),
                "summed_knot_skipped": sum(proofs[k]["summed_knot_skip"] for k in keys),
                "ceiling_skipped": sum(proofs[k]["ceiling_skip"] for k in keys),
                "single_knot_skipped": sum(
                    any(
                        (v["single_knot_nmse_lower_bound"] or 0) > LIMIT
                        for v in proofs[k]["witness_bounds"]
                    )
                    for k in keys
                ),
                "verified": len(fitted),
                "eligible": sum(v["eligible"] for v in fitted),
                "reversed_eligible": sum(
                    v["eligible"] and v["reversed"] for v in fitted
                ),
                "max_eligible_realized": max(
                    (v["realized"] for v in fitted if v["eligible"] and v["reversed"]),
                    default=None,
                ),
            }
        )
    return {
        "events": group["events"],
        "fractions": fractions,
        "ceiling": LIMIT,
        "parent_model": parent["model"],
        "statuses": dict(Counter(v["status"] for v in outcomes.values())),
        "witnesses": [
            {
                "weights": {k: str(w) for k, w in c.weights.items()},
                "time": c.time.tolist(),
                "observed": c.observed.tolist(),
            }
            for c in contrasts
        ],
        "best": best,
        "closest": closest,
        "rate_bounds": rate_bounds,
    }, folds


def experiment(
    root: Path,
    public: Path,
    history: Path,
    source: Path,
    *,
    workers=1,
    replay=False,
    audit=False,
):
    """Run the screened search and optionally fit its exclusions independently."""
    if workers < 1:
        raise ValueError("Need positive worker count")
    if replay:
        prior_result = sealed_read(root / "summary.json")
        if audit and prior_result["status"] == "complete":
            sealed_read(root / "audit.json")
    old, upstream = _verify_sources(public, history, source)
    modules = (screen, ceiling, rates_audit)
    code = [Path(__file__), *(Path(m.__file__) for m in modules)]
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "protected-memory-fraction-1",
            "sources": [old["artifact_sha256"], upstream["artifact_sha256"]],
            "code": {f.name: _hash(f) for f in code},
            "fractions": list(FRACTIONS),
            "refinement": "seven interior points per passing-to-failing F interval",
            "nmse_limit": LIMIT,
            "selection": "both signed extrema, prior protected selection rule",
            "public_train_sha256": old["public_train_sha256"],
        },
    )
    spec = read_seal(public / "specification.json")
    units, reason = paths.prior.contract(
        spec, (public / "proposer_prompt.txt").read_text()
    )
    if reason or not upstream["structure"]:
        return sealed_write(
            root / "summary.json",
            {
                "status": "no_experiment",
                "plan": plan["artifact_sha256"],
                "reason": reason or "no_eligible_parent_driver",
            },
        )
    target = upstream["structure"]["target"]
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    ids = sorted(data)
    paths.check(
        len(ids) == 16 and all(k.startswith("train_") for k in ids),
        "Expected sixteen training events",
    )
    groups, folds = {}, {}
    for parity, name in enumerate(("even", "odd")):
        saved = sealed_read(source / name / "fitting.json")
        group = saved["group"]
        rec, fitting, rates, parent, cells = paths._source(
            history, upstream, name, data
        )
        paths.check(
            saved["plan"] == old["artifact_sha256"]
            and group["source_receipt"] == rec["artifact_sha256"]
            and group["events"] == ids[parity::2] == [e["id"] for e in fitting]
            and group["rates"] == rates
            and all(
                group[k] == rec["group"][k]
                for k in ("turns", "quiet", "scale", "nomination")
            ),
            "Incompatible fitting receipt or split",
        )
        problem = paths.solver.prepare(
            parent["model"],
            fitting,
            group["turns"],
            group["quiet"],
            driver=upstream["structure"]["driver"],
        )
        groups[name], group_folds = _evaluate_group(
            root,
            name,
            group,
            saved["menus"],
            parent,
            fitting,
            problem,
            lambda cells=cells: cells(0, None),
            data,
            parity,
            plan["artifact_sha256"],
            target,
            workers,
            replay,
            audit,
        )
        folds.update(group_folds)
    choice = sealed_write(
        root / "choice.json", {"plan": plan["artifact_sha256"], "folds": folds}
    )
    for fold in folds.values():
        if fold["selected_model"] is None:
            fold["confirmation_nmse"] = None
        else:
            confirm = [data[k] for k in fold["events"]["confirmation"]]
            # Recover the original training scale used on both decision panels.
            train = [data[k]["targets"][target] for k in fold["events"]["fitting"]]
            panel, _ = paths._panel(
                fold["selected_model"],
                confirm,
                target,
                float(np.std(np.concatenate(train))),
            )
            fold["confirmation_nmse"] = panel.get("mean_nmse")
    costs = [r for g in groups.values() for r in g["fractions"]]
    result = sealed_write(
        root / "summary.json",
        {
            "status": "complete",
            "plan": plan["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "groups": groups,
            "folds": folds,
            "target": target,
            "unit": units[target],
            "cells": sum(r["cells"] for r in costs),
            "skipped": sum(r["skipped"] for r in costs),
        },
    )
    if audit:
        sealed_write(
            root / "audit.json",
            {
                "summary": result["artifact_sha256"],
                "cells": result["cells"],
                "separate_audit_fits": result["skipped"],
                "eligible_ids_equal": True,
                "choices_equal": True,
                "group_audits": {
                    n: sealed_read(root / n / "exhaustive-audit.json")[
                        "artifact_sha256"
                    ]
                    for n in groups
                },
            },
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "history", "source"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Also solve the cells excluded by the screen",
    )
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(**vars(args))
    print(json.dumps({k: result.get(k) for k in ("status", "cells", "skipped")}))


if __name__ == "__main__":
    main()
