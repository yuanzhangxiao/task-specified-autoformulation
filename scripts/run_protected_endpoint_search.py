"""Compare fixed-rate fits with and without linear endpoint protection."""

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
from autoformalism.research import witness_endpoint_fit as endpoints
from scripts import run_memory_fraction_search as prior

paths = prior.paths
check = paths.check
ARMS = ("control", "constrained")


def _rate_table(fitting, group, menus, terms, contrasts, target):
    """Rebuild both pre-fit certificates from the same training observations."""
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
    table = []
    for j, term in enumerate(terms):
        polynomials = [
            prior.rates_audit._polynomial(c, term, w)
            for c, w in zip(contrasts, group["witnesses"], strict=True)
        ]
        for ix in prior.rates_audit.shared_slots(group, menus, term):
            rates = group["rates"][ix]
            evidence = [
                prior._rate_evidence(c, y, p, rates, len(fitting), group["scale"])
                for c, y, p in zip(contrasts, observed, polynomials, strict=True)
            ]
            profiles, ceilings = zip(*evidence, strict=True)
            table.append((j, ix, term, rates, profiles, ceilings))
    return table


def _read_control(reference, old, fitting, group, menus, problem, parent, target):
    """Replay the controls, reconstruct their refinement and authenticate the roster."""
    terms = group["nomination"]["nominated"] if group["witnesses"] else []
    contrasts = [
        paths.capacity.prepare_contrast(fitting, target, w) for w in group["witnesses"]
    ]
    table = _rate_table(fitting, group, menus, terms, contrasts, target)
    fractions = list(prior.FRACTIONS) if terms else []
    receipts, screens, live, scored, records = [], {}, [], {}, {}
    for wave in ("coarse", "refinement"):
        saved = sealed_read(reference / f"{wave}-screens.json")
        tasks, _, proofs = prior._fit_wave(
            table, fractions, reference / "fits", old, problem, contrasts, target, True
        )
        check(
            saved["plan"] == old
            and saved["fractions"] == fractions
            and saved["screens"] == proofs,
            f"Reference {wave} screens differ",
        )
        fits = prior._execute(tasks, 1)
        verified, outcomes = prior._features(
            fitting, group, target, fits, terms, contrasts, parent
        )
        receipts.append(saved["artifact_sha256"])
        screens.update(proofs)
        live.extend(tasks)
        scored.update(verified)
        records.update(outcomes)
        if wave == "coarse":
            passing = {
                i["fraction"]
                for _, i in verified.values()
                if i["eligible"] and i["reversed"]
            }
            fractions = prior.refinement_fractions(fractions, passing)
    saved = sealed_read(reference / "search.json")
    check(
        saved["plan"] == old and records == saved["outcomes"],
        "Reference fitting outcomes disagree with independent forecast replay",
    )
    return terms, contrasts, live, scored, records, screens, receipts


def _series(task):
    folder, identity, source, obligations, replay = task
    _, _, term, rates, problem, trials, _ = source
    fits = {}
    for key, fraction, bounds in trials:
        path = folder / key
        if replay and not path.with_suffix(".json").exists():
            raise ValueError(f"Missing constrained fit receipt {key}")
        fit = paths.prior.fixed.pilot.checkpoint(
            path.parent,
            path.name,
            paths.digest([identity, term, rates, bounds, obligations]),
            lambda b=bounds: endpoints.fit_cell(
                problem, *rates, term, contrast_bounds=b, endpoints=obligations
            ),
        )
        if "model" in fit:
            check(fit["endpoint_audit"]["passed"], "Endpoint forecast replay failed")
        fits[key] = (fraction, fit)
    return fits


def _protected_ids(scored, obligations):
    """Identify replayed vectors satisfying every added endpoint check."""
    return {
        k
        for k, (r, _) in scored.items()
        if all(
            r["fitting"]["events"][b["event"]]["features"][b["feature"]] is True
            for b in obligations
        )
    }


def _arm(scored, records, proofs):
    """Report the closest replayed alternatives at every registered fraction."""
    ranked = sorted(
        (i for _, i in scored.values() if i["reversed"]),
        key=lambda i: (-i["realized"], len(i["lost_features"]), i["fit_nmse"], i["id"]),
    )
    fractions = []
    for fraction in sorted({v["fraction"] for v in proofs.values()}):
        keys = [k for k, v in proofs.items() if v["fraction"] == fraction]
        fits = [scored[k][1] for k in keys if k in scored]
        eligible = [i for i in fits if i["eligible"]]
        passing = [i["realized"] for i in eligible if i["reversed"]]
        fractions.append(
            {
                "fraction": fraction,
                "cells": len(keys),
                "skipped": sum(proofs[k]["prune"] for k in keys),
                "verified": len(fits),
                "eligible": len(eligible),
                "reversed_eligible": len(passing),
                "max_eligible_realized": max(passing, default=None),
            }
        )
    return {
        "best": next((i for i in ranked if i["eligible"]), None),
        "closest": next((i for i in ranked if i["fit_nmse"] <= prior.LIMIT), None),
        "fractions": fractions,
        "statuses": dict(Counter(v["status"] for v in records.values())),
    }


def _fallback(affine, fitting, group, target, parent):
    """Restore the original affine memory menu when there is no fitting witness."""
    options = {}
    for ix, fit in enumerate(affine(0, None)):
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
                options[f"memory/{ix:03}"] = row
    return options


def _group(
    folder,
    ref_folder,
    old,
    plan,
    saved,
    fitting,
    parent,
    affine,
    problem,
    target,
    data,
    parity,
    workers,
    replay,
):
    group = saved["group"]
    terms, contrasts, tasks, control, control_records, proofs, refs = _read_control(
        ref_folder, old, fitting, group, saved["menus"], problem, parent, target
    )
    obligations = (
        endpoints.endpoint_constraints(problem, parent["fitting"]) if terms else []
    )
    identity = sealed_write(
        folder / "roster.json",
        {
            "plan": plan,
            "source_fitting": saved["artifact_sha256"],
            "reference_waves": refs,
            "events": group["events"],
            "obligations": obligations,
            "live": [k for k, v in sorted(proofs.items()) if not v["prune"]],
        },
    )["artifact_sha256"]
    fits = {}
    jobs = [(folder / "fits", identity, task, obligations, replay) for task in tasks]
    if workers == 1 or not jobs:
        for job in jobs:
            fits.update(_series(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_series, jobs):
                fits.update(part)
    check(set(fits) == set(control_records), "Mismatched treatment and control cells")
    cold, cold_records = prior._features(
        fitting, group, target, fits, terms, contrasts, parent
    )
    feasible = _protected_ids(control, obligations)
    check(
        _protected_ids(cold, obligations) == set(cold),
        "New endpoint check disagrees with the previous shape check",
    )

    def eligible(scored):
        return {k: r for k, (r, i) in scored.items() if i["eligible"] and i["reversed"]}

    menus = {"control": eligible(control), "constrained": eligible(cold)}
    check(set(menus["control"]) <= feasible, "A fitting survivor failed an endpoint")
    newly_admitted = sorted(menus["constrained"].keys() - menus["control"].keys())
    lost = sorted(menus["control"].keys() - menus["constrained"].keys())
    # Keep qualifying historical vectors independently of the new optimizer.
    menus["retained"] = menus["constrained"] | {
        f"archive/{k}": r
        for k, r in menus["control"].items()
        if k not in menus["constrained"]
        or menus["constrained"][k]["model"] != r["model"]
    }
    if not contrasts:
        fallback = _fallback(affine, fitting, group, target, parent)
        menus = dict.fromkeys(menus, fallback)
    search = sealed_write(
        folder / "search.json",
        {
            "roster": identity,
            "arms": {"control": control_records, "constrained": cold_records},
            "control_endpoint_feasible_ids": sorted(feasible),
        },
    )
    result = {
        "events": group["events"],
        "parent_model": parent["model"],
        "obligations": obligations,
        "scale": group["scale"],
        "witnesses": [
            {
                "weights": {k: str(v) for k, v in c.weights.items()},
                "time": c.time.tolist(),
                "observed": c.observed.tolist(),
            }
            for c in contrasts
        ],
        "cells": len(proofs),
        "skipped": sum(r["prune"] for r in proofs.values()),
        "retained_control_feasible": len(feasible),
        "retained_control_eligible": len(eligible(control)),
        "recovered_ids": newly_admitted,
        "lost_ids": lost,
        "control": _arm(control, control_records, proofs),
        "constrained": _arm(cold, cold_records, proofs),
        "search": search["artifact_sha256"],
    }
    ids = sorted(data)
    folds = {}
    for shift, suffix in enumerate(("a", "b")):
        sid, cid = (
            ids[1 - parity + 2 * shift :: 4],
            ids[1 - parity + 2 * (1 - shift) :: 4],
        )
        selection = [data[k] for k in sid]
        folds[suffix] = {
            "events": {
                "fitting": group["events"],
                "selection": sid,
                "confirmation": cid,
            },
            **{
                a: prior._choose(parent, options, selection, target, group["scale"])
                for a, options in menus.items()
            },
        }
    return result, folds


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
    """Compare frozen controls and independently fitted endpoint constraints."""
    if workers < 1:
        raise ValueError("Need positive worker count")
    if replay:
        sealed_read(root / "summary.json")
    old, upstream = prior._verify_sources(public, history, source)
    ref = sealed_read(reference / "plan.json")
    modules = (prior, prior.screen, prior.ceiling, prior.rates_audit)
    files = [Path(m.__file__) for m in modules]
    check(
        ref["protocol"] == "protected-memory-fraction-1"
        and ref["sources"] == [old["artifact_sha256"], upstream["artifact_sha256"]]
        and ref["public_train_sha256"] == old["public_train_sha256"]
        and ref["code"] == {p.name: prior._hash(p) for p in files}
        and ref["fractions"] == list(prior.FRACTIONS)
        and ref["nmse_limit"] == prior.LIMIT,
        "Incompatible reference plan or code",
    )
    code = [Path(__file__), Path(endpoints.__file__)]
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "protected-endpoint-search-1",
            "reference": ref["artifact_sha256"],
            "code": {p.name: prior._hash(p) for p in code},
            "train_sha256": ref["public_train_sha256"],
            "roster": "frozen control grid, including its fitting-only refinement",
            "fit": "all live cells cold fitted with protected endpoints",
            "selection": "same promotion gates, with a separate archive fallback",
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
    target = upstream["structure"]["target"]
    data = paths.prior.fixed.pilot.load_rows(public, "train")
    check(
        len(data) == 16 and all(k.startswith("train_") for k in data),
        "Expected sixteen training events",
    )
    groups, folds = {}, {}
    for parity, name in enumerate(("even", "odd")):
        saved = sealed_read(source / name / "fitting.json")
        group = saved["group"]
        rec, fitting, rates, parent, affine = paths._source(
            history, upstream, name, data
        )
        check(
            saved["plan"] == old["artifact_sha256"]
            and group["source_receipt"] == rec["artifact_sha256"]
            and group["events"] == sorted(data)[parity::2] == [r["id"] for r in fitting]
            and group["rates"] == rates
            and all(
                group[k] == rec["group"][k]
                for k in ("turns", "quiet", "scale", "nomination")
            ),
            "Incompatible fitting source or split",
        )
        problem = paths.solver.prepare(
            parent["model"],
            fitting,
            group["turns"],
            group["quiet"],
            driver=upstream["structure"]["driver"],
        )
        groups[name], decisions = _group(
            root / name,
            reference / name,
            ref["artifact_sha256"],
            plan["artifact_sha256"],
            saved,
            fitting,
            parent,
            affine,
            problem,
            target,
            data,
            parity,
            workers,
            replay,
        )
        folds.update({name + "_" + suffix: f for suffix, f in decisions.items()})
    choice = sealed_write(
        root / "choice.json", {"plan": plan["artifact_sha256"], "folds": folds}
    )
    prior_choice = sealed_read(reference / "choice.json")
    check(prior_choice["plan"] == ref["artifact_sha256"], "Wrong reference choices")
    for k, fold in folds.items():
        expected = fold["control"] | {"events": fold["events"]}
        check(
            expected == prior_choice["folds"][k], "Control selection replay disagrees"
        )
        held = [data[e] for e in fold["events"]["confirmation"]]
        scale = groups[k.split("_")[0]]["scale"]
        for arm in (*ARMS, "retained"):
            model = fold[arm]["selected_model"]
            score = paths._panel(model, held, target, scale)[0] if model else {}
            fold[arm]["confirmation_nmse"] = score.get("mean_nmse")
    return sealed_write(
        root / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "choice": choice["artifact_sha256"],
            "target": target,
            "unit": units[target],
            "status": "complete",
            "cells": sum(g["cells"] for g in groups.values()),
            "skipped": sum(g["skipped"] for g in groups.values()),
            "groups": groups,
            "folds": folds,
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
