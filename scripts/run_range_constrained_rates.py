"""Compare the same fixed ODE rates with upper excursion enforced during fitting."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_range_fit as solver
from scripts import run_local_endpoint_rates as local

paths, prior, check = local.paths, local.prior, local.check


def _rate(task):
    """Replay all old live cells and fit the ones the extra constraint permits."""
    folder, ref, identity, old_key, problem, loc, term, ends, ranges, bounds, replay = (
        task
    )
    rates, idx = loc["rates"], loc["rate_index"]
    j = identity["grid"]["term_index"]
    key = paths.digest([identity["artifact_sha256"], idx, rates])
    original = loc["exclusions"]
    live = [f for f in bounds if str(f) not in original]
    cert = None
    if live:
        cert = local._checkpoint(
            folder / "certificates" / f"{idx:03}",
            key,
            replay,
            lambda: solver.fraction_certificate(
                problem, term, rates, ends, ranges, bounds[1.0]
            ),
        )
    excluded = {k: "prior/" + v for k, v in original.items()}
    baseline, treatment = {}, {}
    for f in live:
        n, d = f.as_integer_ratio()
        cell = f"{j:02}/{idx:03}/{n}-{d}"
        incumbent = paths._source_checkpoint(
            ref / "fits" / f"{cell}.json", paths.digest([old_key, f, bounds[f]])
        )
        baseline[cell] = (f, incumbent)
        reason = local.refine.skip_fit(cert, f)
        if reason:
            excluded[str(f)] = reason
            continue
        fit = local._checkpoint(
            folder / "fits" / cell,
            paths.digest([key, f, bounds[f], paths.digest(incumbent)]),
            replay,
            lambda f=f, incumbent=incumbent: solver.fit_cell(
                problem,
                *rates,
                term,
                endpoints=ends,
                ranges=ranges,
                contrast_bounds=bounds[f],
                incumbent=incumbent,
            ),
        )
        if "model" in fit:
            check(fit["range_audit"]["passed"], "Range replay failed")
        treatment[cell] = (f, fit)
    return (
        {
            "rate_index": idx,
            "rates": rates,
            "inputs": term["inputs"],
            "cells": len(bounds),
            "exclusions": excluded,
            "fit_count": len(treatment),
            "skipped": len(excluded),
            "status": cert["status"] if cert else "excluded_by_previous_screen",
            "upper_fraction": cert["upper_fraction"] if cert else None,
        },
        baseline,
        treatment,
    )


def _score(fits, fitting, group, target, terms, contrasts, parent):
    return prior._features(fitting, group, target, fits, terms, contrasts, parent)


def _eligible(scored):
    return {k: row for k, (row, i) in scored.items() if i["eligible"] and i["reversed"]}


def _matched_group(
    folder,
    reference,
    endpoints,
    plan,
    plans,
    saved,
    fitting,
    parent,
    affine,
    problem,
    target,
    workers,
    replay,
):
    group = saved["group"]
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    terms = group["nomination"]["nominated"] if contrasts else []
    prior_search, _, fs, earlier, _ = local._reference(
        endpoints,
        plans["endpoint"],
        saved,
        fitting,
        parent,
        target,
        terms,
        contrasts,
        affine,
    )
    prev = sealed_read(reference / "roster.json")
    marks = sealed_read(reference / "search.json")
    grid = prev["grid"]
    ends = local.ep.endpoint_constraints(problem, parent["fitting"]) if terms else []
    ranges = solver.range_constraints(problem, parent["fitting"]) if terms else []
    check(
        prev["plan"] == plans["local"]
        and prev["source"] == saved["artifact_sha256"]
        and prev["baseline"] == prior_search["artifact_sha256"]
        and prev["events"] == group["events"]
        and prev["fractions"] == fs
        and prev["obligations"] == ends
        and marks["roster"] == prev["artifact_sha256"],
        "Local fitting roster or parent differs",
    )
    identity = sealed_write(
        folder / "roster.json",
        {
            "plan": plan,
            "events": group["events"],
            "source": saved["artifact_sha256"],
            "baseline": marks["artifact_sha256"],
            "grid": grid,
            "fractions": fs,
            "obligations": ends,
            "ranges": ranges,
        },
    )
    jobs = []
    if grid:
        term = terms[grid["term_index"]]
        check(term["inputs"] == grid["term"], "Input term changed")
        check(
            [(loc["rate_index"], loc["rates"]) for loc in marks["locations"]]
            == list(enumerate(grid["pairs"])),
            "Reference tested different rates",
        )
        bounds = {f: prior.signed_bounds(contrasts, target, f) for f in fs}
        for loc in marks["locations"]:
            old_key = paths.digest(
                [
                    prev["artifact_sha256"],
                    loc["rate_index"],
                    loc["rates"],
                    term,
                    ends,
                    bounds[1.0],
                ]
            )
            jobs.append(
                (
                    folder,
                    reference,
                    identity,
                    old_key,
                    problem,
                    loc,
                    term,
                    ends,
                    ranges,
                    bounds,
                    replay,
                )
            )
    if jobs and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_rate, jobs))
    else:
        results = list(map(_rate, jobs))
    locations = [loc for loc, _, _ in results]
    oldfits = {k: v for _, fits, _ in results for k, v in fits.items()}
    fits = {k: v for _, _, part in results for k, v in part.items()}
    base_scores, old_outcomes = _score(
        oldfits, fitting, group, target, terms, contrasts, parent
    )
    check(old_outcomes == marks["outcomes"], "Endpoint fitting replay differs")
    scored, outcomes = _score(fits, fitting, group, target, terms, contrasts, parent)
    old_good, new_good = _eligible(base_scores), _eligible(scored)
    # A verified range cap cannot exclude a forecast already satisfying both
    # sides of every previously passing excursion and the other requirements.
    check(set(old_good) <= fits.keys(), "Range proof excluded a qualified incumbent")
    for k, out in outcomes.items():
        out["range_fit_source"] = fits[k][1]["range_fit_source"]
    same = sorted(
        k
        for k in new_good.keys() & old_good.keys()
        if new_good[k]["model"] == old_good[k]["model"]
    )
    original_menu = earlier | {
        f"local/{k}": r
        for k, r in old_good.items()
        if k not in marks["overlap_verified"]
    }
    added = {f"range/{k}": r for k, r in new_good.items() if k not in same}
    search = sealed_write(
        folder / "search.json",
        {
            "roster": identity["artifact_sha256"],
            "outcomes": outcomes,
            "locations": locations,
            "overlap_verified": same,
        },
    )
    reused = sum(
        fit["range_fit_source"] == "replayed_endpoint_optimum"
        for _, fit in fits.values()
    )
    info = {
        "events": group["events"],
        "scale": group["scale"],
        "parent_model": parent["model"],
        "obligations": ends,
        "ranges": ranges,
        "grid": grid,
        "fractions": fs,
        "witnesses": [
            {
                "weights": {k: str(v) for k, v in c.weights.items()},
                "observed": c.observed.tolist(),
                "time": c.time.tolist(),
            }
            for c in contrasts
        ],
        "baseline_best": local._best(base_scores, eligible=True),
        "best": local._best(scored, eligible=True),
        "closest": local._best(scored, eligible=False),
        "locations": locations,
        "search": search["artifact_sha256"],
        "cells": sum(loc["cells"] for loc in locations),
        "skipped": sum(loc["skipped"] for loc in locations),
        "old_fit_count": len(oldfits),
        "fit_count": len(fits),
        "reused_count": reused,
        "solve_count": len(fits) - reused,
        "verified": len(scored),
        "statuses": dict(Counter(v["status"] for v in outcomes.values())),
        "old_signed_eligible": len(old_good),
        "signed_eligible": len(new_good),
        "added_options": len(added),
        "matched_fit_count": len(same),
        "new_eligible_cells": sorted(new_good.keys() - old_good.keys()),
        "lost_eligible_cells": sorted(old_good.keys() - new_good.keys()),
    }
    return info, {"baseline": original_menu, "expanded": original_menu | added}


def experiment(
    root, public, history, source, endpoints, reference, *, workers=1, replay=False
):
    """Replay the same fitting tasks, retain old models and seal the choices."""
    check(workers > 0, "Need positive worker count")
    if replay:
        sealed_read(root / "summary.json")
    ancestor, upstream = prior._verify_sources(public, history, source)
    ep_plan = sealed_read(endpoints / "plan.json")
    ref = sealed_read(reference / "plan.json")
    check(
        ep_plan["protocol"] == "protected-endpoint-search-1"
        and ep_plan["code"] == local._code(local.old, local.ep)
        and ref["protocol"] == "local-endpoint-rate-search-1"
        and ref["source"] == ancestor["artifact_sha256"]
        and ref["reference"] == ep_plan["artifact_sha256"]
        and ref["train_sha256"]
        == ep_plan["train_sha256"]
        == ancestor["public_train_sha256"]
        and ref["code"]
        == local._code(local.refine, local.ceiling, local.old, local.ep, prior, local),
        "Local rate experiment differs",
    )
    plans = {"local": ref["artifact_sha256"], "endpoint": ep_plan["artifact_sha256"]}
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "range-constrained-rates-1",
            "source": ref["artifact_sha256"],
            "train_sha256": ref["train_sha256"],
            "code": local._code(solver, local, local.ceiling, local.ep)
            | {Path(__file__).name: prior._hash(Path(__file__))},
            "roster": "identical terms, rates, fractions and training splits",
            "selection": "previous menu plus newly qualified range-constrained models",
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
                "plan": plan["artifact_sha256"],
                "status": "no_experiment",
                "reason": reason or "no_eligible_parent_driver",
                "cells": 0,
                "skipped": 0,
            },
        )
    target, driver = (upstream["structure"][k] for k in ("target", "driver"))
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    ids = sorted(data)
    check(
        len(ids) == 16 and all(k.startswith("train_") for k in ids), "Unexpected events"
    )
    groups, folds = {}, {}
    for parity, name in enumerate(("even", "odd")):
        saved = sealed_read(source / name / "fitting.json")
        group = saved["group"]
        rec, fitrows, rates, parent, affine = paths._source(
            history, upstream, name, data
        )
        check(
            saved["plan"] == ancestor["artifact_sha256"]
            and group["source_receipt"] == rec["artifact_sha256"]
            and group["events"] == ids[parity::2] == [e["id"] for e in fitrows]
            and group["rates"] == rates
            and all(
                group[k] == rec["group"][k]
                for k in ("turns", "quiet", "scale", "nomination")
            ),
            "Fitting split or model changed",
        )
        problem = paths.solver.prepare(
            parent["model"], fitrows, group["turns"], group["quiet"], driver=driver
        )
        groups[name], menus = _matched_group(
            root / name,
            reference / name,
            endpoints / name,
            plan["artifact_sha256"],
            plans,
            saved,
            fitrows,
            parent,
            affine,
            problem,
            target,
            workers,
            replay,
        )
        for shift, suffix in enumerate(("a", "b")):
            sit, cit = (
                ids[1 - parity + 2 * shift :: 4],
                ids[1 - parity + 2 * (1 - shift) :: 4],
            )
            folds[name + "_" + suffix] = {
                "events": {
                    "fitting": group["events"],
                    "selection": sit,
                    "confirmation": cit,
                },
                **{
                    a: prior._choose(
                        parent, m, [data[k] for k in sit], target, group["scale"]
                    )
                    for a, m in menus.items()
                },
                "scalar": {"selected": "parent", "selected_model": parent["model"]},
            }
    receipt = sealed_write(
        root / "choice.json", {"plan": plan["artifact_sha256"], "folds": folds}
    )
    control = sealed_read(reference / "choice.json")
    check(control["plan"] == plans["local"], "Wrong control choices")
    for k, fold in folds.items():
        prev = control["folds"][k]
        check(
            fold["baseline"] == prev["expanded"] and fold["events"] == prev["events"],
            "Control selection changed",
        )
        for arm in ("scalar", "baseline", "expanded"):
            model = fold[arm]["selected_model"]
            events = [data[e] for e in fold["events"]["confirmation"]]
            outcome = (
                paths._panel(model, events, target, groups[k.split("_")[0]]["scale"])[0]
                if model
                else {}
            )
            fold[arm]["confirmation_nmse"] = outcome.get("mean_nmse")
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choice": receipt["artifact_sha256"],
            "status": "complete",
            "target": target,
            "unit": units[target],
            "groups": groups,
            "folds": folds,
            "cells": sum(g["cells"] for g in groups.values()),
            "skipped": sum(g["skipped"] for g in groups.values()),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "history", "source", "endpoints", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        out = experiment(**vars(args))
    print(json.dumps({k: out[k] for k in ("status", "cells", "skipped")}))


if __name__ == "__main__":
    main()
