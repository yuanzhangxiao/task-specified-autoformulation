"""Discover terminal readouts from the sealed two-peak training fits."""

from __future__ import annotations

import argparse
import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.research import (
    initial_order_witness,
    readout_direction,
    terminal_diagnostic,
)
from autoformalism.research import readout_discovery as search
from autoformalism.research.revision_feasibility import removals
from scripts import fit_cascade_disposal as study
from scripts import run_double_peak as f
from scripts.run_revision_search import prepare

ROOT = Path("output/orion-auto-readout-20261214")


def shortlist(tables: list[dict]) -> dict:
    """Retain separate additive and product controls even if mixed terms win."""

    def select(predicate):
        return search.choose(
            [
                {k: r for k, r in table.items() if predicate(r["terms"])}
                for table in tables
            ]
        )

    return {
        "any": search.choose(tables),
        "products": select(lambda terms: all(len(t) == 2 for t in terms)),
        "additive": select(lambda terms: all(len(t) == 1 for t in terms)),
    }


def stability(results: list[dict]) -> list:
    """Remove whole input groups from the conditional selection and gain fits."""
    if any(r["ids"] != results[0]["ids"] for r in results):
        raise ValueError("Different event rosters")
    out = []
    for folds in zip(*(r["folds"] for r in results), strict=True):
        omit = folds[0]["omitted"]
        if any(fold["omitted"] != omit for fold in folds):
            raise ValueError("Different input groups")
        ix = [results[0]["ids"].index(k) for k in omit]
        profiles = [fold["profiles"] for fold in folds]
        key = search.choose(profiles)
        out.append(
            {
                "omitted": omit,
                "key": key,
                "omitted_nmse": [
                    float(np.mean(np.array(p[key]["per_event"])[ix])) for p in profiles
                ]
                if key
                else [],
            }
        )
    return out


def exclusions(tables: list[dict], key: str | None) -> dict:
    """Remove each winning atom in turn and allow all the other terms to compete."""
    if key is None:
        return {}
    out = {}
    for term in tables[0][key]["terms"]:
        reduced = [
            {k: r for k, r in t.items() if term not in r["terms"]} for t in tables
        ]
        alternative = search.choose(reduced)
        out["*".join(term)] = {
            "key": alternative,
            "nmse": [t[alternative]["nmse"] for t in reduced] if alternative else [],
        }
    return out


def _review(e, params, name, key, result, item, panels, meals):
    """Independently verify the fitted graph. Keep the original verdict intact."""
    ctx = search.context(e)
    if key is None:
        spec, best = result["spec"], result["best"]
        memories = [ctx.memory, search.LAG]
    else:
        spec, point = search.materialize(e, params, result, key)
        best = result["eligible"][key] | {"parameters": point}
        memories = [search.LAG]
    child = search.build(e, spec)
    review = study.review(child, best, item, panels[study.PARENT], panels[name], meals)
    review.update(tau=best["tau"], key=key)
    review["supplement"] = readout_direction.check(
        child, best["parameters"], ctx.source, ctx.target, memories
    )
    if key is not None and review["curves"]:
        review["initial"] = search.initial_diagnostic(
            child, best["parameters"], ctx.target, review["curves"]
        )
    return review


def _panel(root, plan, panels, jobs, meals):
    """Run the same conditional test on the parent and both revised solutions."""

    def stage(key, fn, *args, **kwargs):
        return f.checkpoint(
            root / "fits",
            key,
            f.content_hash([plan, key]),
            partial(fn, *args, **kwargs),
        )

    tests, branches = {}, {}
    for name, (data, params) in jobs.items():
        obj = prepare(*data, 100)
        e = obj.engine
        e.set_resolution(16)
        ctx = search.context(e)
        caps = study.budgets(panels[study.PARENT], panels[name], e.scales)
        reference = study.checks.error(panels[study.PARENT], e.scales)[1][ctx.target]
        extra = removals(obj)
        tests[name] = stage(
            "diagnose-" + name,
            terminal_diagnostic.diagnose,
            e,
            ctx.target,
            params,
            extra,
            caps,
            reference=reference,
        )
        print(name, tests[name]["action"], flush=True)
        if name in study.STARTS:
            branches[name] = (e, params, extra, caps)
    if any(tests[k]["action"] != "probe_structure" for k in branches):
        return {"diagnosis": tests, "action": "withhold_structure_search"}

    results = {}
    for name, args in branches.items():
        results[name] = stage("screen-" + name, search.screen, *args, ordered=True)
    screens = list(results.values())
    shortlist_keys = shortlist([r["eligible"] for r in screens])
    summary = {
        "diagnosis": tests,
        "action": "diagnostic_only",
        "shortlist": shortlist_keys,
        "stability": stability(screens),
        "exclusions": exclusions(
            [s["eligible"] for s in screens], shortlist_keys["any"]
        ),
        "screen": {
            k: {
                field: s[field]
                for field in ("n_supports", "grid", "diagnostics", "scales")
            }
            for k, s in results.items()
        },
        "reviews": {},
    }
    print(shortlist_keys, flush=True)

    def replay(label, name, key, table):
        e, params = branches[name][:2]
        r = stage(
            label + "-" + name,
            _review,
            e,
            params,
            name,
            key,
            table,
            jobs[name][0][1],
            panels,
            meals,
        )
        print(
            label,
            name,
            r.get("per_target"),
            r["issues"],
            r.get("initial", {}).get("margin_misses"),
            flush=True,
        )
        summary["reviews"].setdefault(label, {})[name] = r
        return r

    for name, args in branches.items():
        ctrl = stage(
            "baseline-" + name,
            search.additive_control,
            *args,
            results[name]["grid"],
            tests[name]["reference"],
        )
        if ctrl["best"]:
            replay("original_plus_lag", name, None, ctrl)
        for label, key in shortlist_keys.items():
            if key is not None:
                replay(label, name, key, results[name])

    def compare(label, tables, field, key):
        if key is None or any(key not in s[field] for s in tables.values()):
            return
        for name, s in tables.items():
            review = replay(label, name, key, s | {"eligible": s[field]})
            if field == "ordered" and review.get("initial", {}).get("margin_misses"):
                raise ValueError("Lost order constraint on independent replay")

    # Keep changes to initial state, gains and equation support distinguishable.
    if any(
        r.get("initial", {}).get("margin_misses", 0)
        for rev in summary["reviews"].values()
        for r in rev.values()
    ):
        shared = {}
        for name, args in branches.items():
            e = args[0]
            driver = search.context(e).source
            initial = float(np.median([r.targets[driver][0] for r in e.rows]))
            shared[name] = stage(
                "shared-" + name,
                search.screen,
                *args,
                initial=initial,
                omit_groups=False,
                ordered=True,
            )
        summary["order_search"] = {}
        for label, tables in (("observed", results), ("common", shared)):
            choices = [s["ordered"] for s in tables.values()]
            key = search.choose(choices)
            summary["order_search"][label] = {
                "key": key,
                "exclusions": exclusions(choices, key),
                "diagnostics": {k: s["diagnostics"] for k, s in tables.items()},
            }
            compare(label + "_ordered", tables, "ordered", key)
        for label in ("any", "products"):
            key = shortlist_keys[label]
            compare("shared_" + label, shared, "eligible", key)
            compare("ordered_" + label, shared, "ordered", key)
        key = summary["order_search"]["common"]["key"]
        compare("same_terms_without_order", shared, "eligible", key)
    return summary


def feedback(summary: dict) -> dict:
    """Compact evidence for a proposer. Diagnostic fits cannot change acceptance."""
    payload = {
        "scope": "Twelve training events, fixed upstream trajectories, two starts",
        "action": summary["action"],
        "status": "No automatic replacement",
        "diagnoses": {
            name: {
                k: diag.get(k)
                for k in (
                    "action",
                    "target",
                    "reason",
                    "reference",
                    "current_nmse",
                    "numerical_lower_bound",
                    "guarded_nmse",
                )
            }
            for name, diag in summary["diagnosis"].items()
        },
        "conditional_omissions": summary.get("stability", []),
        "exclusions": summary.get("exclusions", {}),
        "comparisons": {},
    }
    for label, pair in summary.get("reviews", {}).items():
        rows = {}
        for name, r in pair.items():
            diag = summary["diagnosis"][name]
            target = diag["target"]
            initial = r.get("initial", {})
            rows[name] = {
                "terms": r["key"],
                "tau": r["tau"],
                "nmse": r.get("nmse"),
                "target_nmse": r.get("per_target", {}).get(target),
                "issues": r["issues"],
                "supplementary_sign": r["supplement"]["status"],
                "initial": {
                    k: initial[k]
                    for k in ("pairs", "reversed_or_tied", "margin_misses", "witnesses")
                    if k in initial
                },
            }
        payload["comparisons"][label] = rows
    return payload


def run(root: Path) -> dict:
    """Resume only identical computations. Never modify the upstream panel."""
    panels, jobs, meals = study.inputs()
    modules = (
        study,
        study.model,
        study.checks,
        study.feasible_readout,
        study.metrics,
        study.features,
        study.peaks,
        search,
        initial_order_witness,
        readout_direction,
        terminal_diagnostic,
    )
    code = f.identity() | {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), *(Path(m.__file__) for m in modules))
    }
    with f._lock(root):
        plan = f.sealed_write(
            root / "plan.json",
            {
                "source": study.SOURCE,
                "code": code,
                "jobs": f.content_hash(jobs),
                "ids": [c["trajectory_id"] for c in panels[study.PARENT]],
            },
        )
        summary = _panel(root, plan, panels, jobs, meals)
        summary["plan"] = plan["artifact_sha256"]
        result = f.sealed_write(root / "summary.json", summary)
        f.sealed_write(
            root / "feedback.json",
            feedback(summary) | {"source": result["artifact_sha256"]},
        )
        return result


def plot(root: Path) -> None:
    """Render the same fitting rows and frozen upstream comparisons."""
    from scripts.report_cascade_disposal import render

    panels, _, _ = study.inputs()
    saved = f.sealed_read(root / "summary.json")
    for label, rev in saved.get("reviews", {}).items():
        if label not in {"any", "products", "common_ordered", "observed_ordered"}:
            continue
        if set(rev) == set(study.STARTS) and all(r["curves"] for r in rev.values()):
            display = panels | {
                k.replace("Cascade", "Repaired"): r["curves"] for k, r in rev.items()
            }
            (root / label).mkdir(exist_ok=True)
            render(display, root / label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    print(run(args.root)["artifact_sha256"])
    if args.plot:
        plot(args.root)
