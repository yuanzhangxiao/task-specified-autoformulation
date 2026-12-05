"""Refine the rates of one fitting-nominated input product under prior protections."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import witness_rate_refinement as refine
from scripts import audit_endpoint_fraction_ceiling as ceiling
from scripts import run_protected_endpoint_search as old

paths, prior, ep, check = old.paths, old.prior, old.endpoints, old.check


def _code(*modules):
    return {Path(m.__file__).name: prior._hash(Path(m.__file__)) for m in modules}


def _checkpoint(path, identity, replay, calculate):
    if replay and not path.with_suffix(".json").is_file():
        raise ValueError(f"Missing local rate receipt {path}")
    return paths.prior.fixed.pilot.checkpoint(
        path.parent, path.name, identity, calculate
    )


def _one_rate(task):
    (
        folder,
        roster,
        index,
        pair,
        j,
        term,
        problem,
        obligations,
        bounds,
        evidence,
        target,
        replay,
    ) = task
    key = paths.digest([roster, index, pair, term, obligations, bounds[1.0]])
    cert = _checkpoint(
        folder / "certificates" / f"{index:03}",
        key,
        replay,
        lambda: ceiling._cell(problem, term, pair, obligations, bounds[1.0]),
    )
    live, skipped = [], {}
    for fraction in bounds:
        reason = refine.skip_fit(cert, fraction)
        if reason:
            skipped[fraction] = reason
        else:
            live.append(fraction)

    def additional_exclusions():
        profiles = [
            prior._rate_evidence(*args[:3], pair, *args[3:]) for args in evidence
        ]
        table = [
            (j, index, term, pair, [p for p, _ in profiles], [c for _, c in profiles])
        ]
        _, _, verdicts = prior._fit_wave(
            table,
            live,
            folder,
            roster,
            problem,
            [row[0] for row in evidence],
            target,
            False,
        )
        return {k: v["prune"] for k, v in verdicts.items()}

    nmse_excludes = (
        _checkpoint(
            folder / "nmse-screens" / f"{index:03}",
            paths.digest([key, cert, live]),
            replay,
            additional_exclusions,
        )
        if live
        else {}
    )
    fits = {}
    for f in live:
        n, d = f.as_integer_ratio()
        name = f"{j:02}/{index:03}/{n}-{d}"
        if nmse_excludes[name]:
            skipped[f] = "contrast_nmse_bound"
            continue
        fit = _checkpoint(
            folder / "fits" / name,
            paths.digest([key, f, bounds[f]]),
            replay,
            lambda b=bounds[f]: ep.fit_cell(
                problem, *pair, term, contrast_bounds=b, endpoints=obligations
            ),
        )
        if "model" in fit:
            check(fit["endpoint_audit"]["passed"], "Endpoint fit failed replay")
        fits[name] = (f, fit)
    return {
        "rate_index": index,
        "rates": pair,
        "inputs": term["inputs"],
        "status": cert["status"],
        "upper_fraction": cert["upper_fraction"],
        "cells": len(bounds),
        "skipped": len(skipped),
        "fit_count": len(fits),
        "exclusions": {str(f): skipped[f] for f in sorted(skipped)},
    }, fits


def _reference(
    folder, ref_plan, saved, fitting, parent, target, terms, contrasts, affine
):
    """Recover the comparator menu using only source-group fitting receipts."""
    group = saved["group"]
    roster = sealed_read(folder / "roster.json")
    search = sealed_read(folder / "search.json")
    records = search["arms"]["constrained"]
    check(
        roster["plan"] == ref_plan
        and roster["source_fitting"] == saved["artifact_sha256"]
        and roster["events"] == group["events"]
        and set(roster["live"]) == set(records)
        and search["roster"] == roster["artifact_sha256"],
        "Endpoint comparator fitting lineage differs",
    )
    passing = {
        v["fraction"]
        for v in search["arms"]["control"].values()
        if v.get("reversed") and v["eligible"] and v["fraction"] in prior.FRACTIONS
    }
    fractions = sorted(
        set(prior.FRACTIONS) | set(prior.refinement_fractions(prior.FRACTIONS, passing))
    )
    fits = {}
    for k, r in records.items():
        if not (r.get("reversed") and r["eligible"]):
            continue
        j, i, level = k.split("/")
        f = r["fraction"]
        check(
            f in fractions
            and tuple(map(int, level.split("-"))) == f.as_integer_ratio(),
            "Incompatible reference fraction",
        )
        term, pair = terms[int(j)], group["rates"][int(i)]
        key = paths.digest(
            [
                roster["artifact_sha256"],
                term,
                pair,
                prior.signed_bounds(contrasts, target, f),
                roster["obligations"],
            ]
        )
        fit = paths._source_checkpoint(folder / "fits" / f"{k}.json", key)
        fits[k] = (f, fit)
    scored, replayed = prior._features(
        fitting, group, target, fits, terms, contrasts, parent
    )
    check(all(records[k] == v for k, v in replayed.items()), "Comparator score differs")
    menu = (
        {k: r for k, (r, _) in scored.items()}
        if contrasts
        else old._fallback(affine, fitting, group, target, parent)
    )
    return search, roster, fractions, menu, _best(scored, eligible=True)


def _best(scores, *, eligible):
    candidates = (
        i
        for _, i in scores.values()
        if i["reversed"]
        and (i["eligible"] if eligible else i["fit_nmse"] <= prior.LIMIT)
    )
    return min(
        candidates,
        key=lambda i: (-i["realized"], len(i["lost_features"]), i["fit_nmse"], i["id"]),
        default=None,
    )


def _prior_grid(folder, saved, train_sha, terms):
    """Bind the finite nomination menu to the previous audit's fitting-only plan."""
    plan = sealed_read(folder / "plan.json")
    summary = sealed_read(folder / "summary.json")
    group = saved["group"]
    check(
        plan["protocol"] == "linear-endpoint-fraction-audit-1"
        and plan["code"] == _code(ceiling, ep, prior)
        and plan["source"] == saved["artifact_sha256"]
        and plan["train_sha256"] == train_sha
        and plan["fitting_events"] == group["events"]
        and summary["plan"] == plan["artifact_sha256"],
        "Incompatible fitting certificate source",
    )
    rows = summary["rows"]
    expected = [
        (j, i, t["inputs"], group["rates"][i])
        for j, t in enumerate(terms)
        for i in prior.rates_audit.shared_slots(group, saved["menus"], t)
    ]
    check(
        [(r["term_index"], r["rate_index"], r["term"], r["rates"]) for r in rows]
        == expected,
        "Previous certificate grid changed",
    )
    return summary["artifact_sha256"], refine.nominate_grid(rows)


def _contrast_inputs(contrasts, group, target, term):
    evidence = []
    for c, w in zip(contrasts, group["witnesses"], strict=True):
        observed = [
            sum(
                v * Fraction(float(c.rows[k]["targets"][target][i]))
                for k, v in c.weights.items()
            )
            for i in range(len(c.time))
        ]
        evidence.append(
            (
                c,
                observed,
                prior.rates_audit._polynomial(c, term, w),
                len(group["events"]),
                group["scale"],
            )
        )
    return evidence


def _search(
    folder,
    reference,
    plan,
    ref_plan,
    saved,
    fitting,
    parent,
    target,
    problem,
    affine,
    train_sha,
    workers,
    replay,
):
    group = saved["group"]
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    terms = group["nomination"]["nominated"] if contrasts else []
    previous, old_roster, fractions, base, baseline_best = _reference(
        reference, ref_plan, saved, fitting, parent, target, terms, contrasts, affine
    )
    archive, grid = (
        _prior_grid(reference / "linear-ceiling", saved, train_sha, terms)
        if terms
        else (None, None)
    )
    obligations = ep.endpoint_constraints(problem, parent["fitting"]) if terms else []
    check(old_roster["obligations"] == obligations, "Endpoint obligations changed")
    identity = sealed_write(
        folder / "roster.json",
        {
            "plan": plan,
            "source": saved["artifact_sha256"],
            "baseline": previous["artifact_sha256"],
            "ceiling": archive,
            "events": group["events"],
            "fractions": fractions,
            "grid": grid,
            "obligations": obligations,
        },
    )["artifact_sha256"]
    tasks = []
    if grid:
        j = grid["term_index"]
        term = terms[j]
        evidence = _contrast_inputs(contrasts, group, target, term)
        bounds = {f: prior.signed_bounds(contrasts, target, f) for f in fractions}
        tasks = [
            (
                folder,
                identity,
                i,
                pair,
                j,
                term,
                problem,
                obligations,
                bounds,
                evidence,
                target,
                replay,
            )
            for i, pair in enumerate(grid["pairs"])
        ]
    if tasks and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one_rate, tasks))
    else:
        results = list(map(_one_rate, tasks))
    locations = [location for location, _ in results]
    fits = {k: v for _, values in results for k, v in values.items()}
    scored, outcomes = prior._features(
        fitting, group, target, fits, terms, contrasts, parent
    )
    # At shared rates every independently fitted model must replay identically.
    matched = []
    if grid:
        records = previous["arms"]["constrained"]
        for k, (_, fit) in fits.items():
            term, loc, level = k.split("/")
            ix = grid["old_pair_indices"].get(str(int(loc)))
            if ix is None:
                continue
            original = f"{term}/{ix:03}/{level}"
            if original in records:
                ref = sealed_read(reference / "fits" / f"{original}.json")["result"]
                check(fit == ref, "Overlap did not reproduce previous fit")
                matched.append(k)
        for loc, ix in grid["old_pair_indices"].items():
            for k, r in records.items():
                j, i, level = k.split("/")
                if int(j) == grid["term_index"] and int(i) == ix and r.get("eligible"):
                    check(
                        f"{j}/{int(loc):03}/{level}" in fits,
                        "Certificate excluded a qualifying comparator",
                    )
    mark = sealed_write(
        folder / "search.json",
        {
            "roster": identity,
            "locations": locations,
            "outcomes": outcomes,
            "overlap_verified": matched,
        },
    )
    candidates = {
        f"local/{k}": row
        for k, (row, i) in scored.items()
        if i["reversed"] and i["eligible"] and k not in matched
    }
    result = {
        "events": group["events"],
        "scale": group["scale"],
        "parent_model": parent["model"],
        "obligations": obligations,
        "grid": grid,
        "fractions": fractions,
        "witnesses": [
            {
                "weights": {k: str(v) for k, v in c.weights.items()},
                "time": c.time.tolist(),
                "observed": c.observed.tolist(),
            }
            for c in contrasts
        ],
        "best": _best(scored, eligible=True),
        "closest": _best(scored, eligible=False),
        "baseline_best": baseline_best,
        "locations": locations,
        "search": mark["artifact_sha256"],
        "cells": sum(row["cells"] for row in locations),
        "skipped": sum(row["skipped"] for row in locations),
        "fit_count": len(fits),
        "verified": len(scored),
        "statuses": dict(Counter(v["status"] for v in outcomes.values())),
        "signed_eligible": sum(
            i["eligible"] and i["reversed"] for _, i in scored.values()
        ),
        "added_options": len(candidates),
        "matched_fit_count": len(matched),
    }
    return result, {"baseline": base, "expanded": base | candidates}


def experiment(
    root: Path,
    public: Path,
    history: Path,
    source: Path,
    reference: Path,
    *,
    workers=1,
    replay=False,
):
    """Refine a training-nominated term and seal choices before confirmation."""
    check(workers > 0, "Need positive worker count")
    if replay:
        sealed_read(root / "summary.json")
    ancestor, upstream = prior._verify_sources(public, history, source)
    ref = sealed_read(reference / "plan.json")
    check(
        ref["protocol"] == "protected-endpoint-search-1"
        and ref["code"] == _code(old, ep)
        and ref["train_sha256"] == ancestor["public_train_sha256"],
        "Endpoint reference plan differs",
    )
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "local-endpoint-rate-search-1",
            "source": ancestor["artifact_sha256"],
            "reference": ref["artifact_sha256"],
            "train_sha256": ref["train_sha256"],
            "code": _code(refine, ceiling, old, ep, prior)
            | {Path(__file__).name: prior._hash(Path(__file__))},
            "nomination": "one term and nearby rates from fitting-only upper bounds",
            "fractions": "original coarse and control-refined fitting demands",
            "selection": "add fitting survivors to the original endpoint menu",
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
        len(ids) == 16 and all(i.startswith("train_") for i in ids),
        "Training panel differs",
    )
    groups, folds = {}, {}
    for parity, name in enumerate(("even", "odd")):
        saved = sealed_read(source / name / "fitting.json")
        group = saved["group"]
        rec, fitting, rates, parent, affine = paths._source(
            history, upstream, name, data
        )
        check(
            saved["plan"] == ancestor["artifact_sha256"]
            and group["source_receipt"] == rec["artifact_sha256"]
            and group["events"] == ids[parity::2] == [e["id"] for e in fitting]
            and group["rates"] == rates
            and all(
                group[k] == rec["group"][k]
                for k in ("turns", "quiet", "scale", "nomination")
            ),
            "Incompatible fitting lineage or split",
        )
        problem = paths.solver.prepare(
            parent["model"], fitting, group["turns"], group["quiet"], driver=driver
        )
        groups[name], menus = _search(
            root / name,
            reference / name,
            plan["artifact_sha256"],
            ref["artifact_sha256"],
            saved,
            fitting,
            parent,
            target,
            problem,
            affine,
            ref["train_sha256"],
            workers,
            replay,
        )
        for shift, suffix in enumerate(("a", "b")):
            sel = ids[1 - parity + 2 * shift :: 4]
            conf = ids[1 - parity + 2 * (1 - shift) :: 4]
            folds[f"{name}_{suffix}"] = {
                "events": {
                    "fitting": group["events"],
                    "selection": sel,
                    "confirmation": conf,
                },
                **{
                    arm: prior._choose(
                        parent, options, [data[i] for i in sel], target, group["scale"]
                    )
                    for arm, options in menus.items()
                },
                "scalar": {"selected": "parent", "selected_model": parent["model"]},
            }
    choice = sealed_write(
        root / "choice.json", {"plan": plan["artifact_sha256"], "folds": folds}
    )
    old_choice = sealed_read(reference / "choice.json")
    check(old_choice["plan"] == ref["artifact_sha256"], "Wrong previous choices")
    for key, fold in folds.items():
        check(
            fold["baseline"] == old_choice["folds"][key]["constrained"]
            and fold["events"] == old_choice["folds"][key]["events"],
            "Historical selection differs on replay",
        )
        for arm in ("baseline", "expanded", "scalar"):
            model = fold[arm]["selected_model"]
            held = [data[i] for i in fold["events"]["confirmation"]]
            score = (
                paths._panel(model, held, target, groups[key.split("_")[0]]["scale"])[0]
                if model
                else {}
            )
            fold[arm]["confirmation_nmse"] = score.get("mean_nmse")
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choice": choice["artifact_sha256"],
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
    for arg in ("root", "public", "history", "source", "reference"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(**vars(args))
    print(json.dumps({k: result[k] for k in ("status", "cells", "skipped")}))


if __name__ == "__main__":
    main()
