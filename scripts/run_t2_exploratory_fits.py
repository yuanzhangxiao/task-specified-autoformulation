"""Compare fit allocations for eligible equation revisions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import revision_allocation as allocation
from scripts import run_t2_witness_revision as prior
from scripts.check_t2_witness_screen import permitted_rows

PROTOCOL = "t2-exploratory-fits-v1"
DEFAULT = prior.DEFAULT.parent / PROTOCOL
POLICIES = {
    "screened": "screen",
    "exploratory": "explore",
    "ranked": "profile",
    "unary": "unary",
}
NAMED = ("saturate:glucose", "gate:meal:glucose")
WIDTH = 2


def plan_trial(root: Path, rows: dict, budget: int) -> dict:
    """Bind the original training folds and register every comparator before fitting."""
    if type(budget) is not int or budget < 2:
        raise ValueError("An integer budget of at least two evaluations is required")
    old = sealed_read(prior.DEFAULT / "plan.json")
    expected = prior.make_plan(rows, old["budget_per_fit"], old["width"])
    if expected != {k: v for k, v in old.items() if k != "artifact_sha256"}:
        raise ValueError("Earlier model, training data, or code changed")
    return sealed_write(
        root / "plan.json",
        {
            "protocol": PROTOCOL,
            "source_plan": old["artifact_sha256"],
            "panels": old["panels"],
            "training_sha256": old["training_sha256"],
            "width": WIDTH,
            "budget": budget,
            "policies": [*POLICIES, "two_hypotheses"],
            "named_hypotheses": list(NAMED),
            "parent_decisions": old["parent_decisions"],
            "code": {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), Path(allocation.__file__))
            },
            "selection_rule": old["selection"],
            "primary_endpoint": (
                "Joint peak, height, glucose-insulin timing and recovery on "
                "omitted meal-only events. Equal-event mean three-target NMSE."
            ),
            "scope": (
                "Development replay. Earlier selection scores for these families "
                "and omitted scores for the parent informed the experiment design."
            ),
            "test_accessed": False,
            "official_validation_accessed": False,
        },
    )


def allocate_folds(root: Path, plan: dict) -> dict:
    """Prespecify every nonlinear fit using only the sealed preliminary profiles."""
    entries = {}
    ancestor = sealed_read(prior.DEFAULT / "plan.json")
    for f, split in plan["panels"].items():
        nomination = sealed_read(prior.DEFAULT / "nominations" / f"{f}.json")
        # This ancestor identifies the frozen fit and event partition.
        parent_decision = sealed_read(prior.last.SOURCE / "decisions" / f"{f}.json")
        if parent_decision["artifact_sha256"] != ancestor["parent_decisions"][
            f
        ] or nomination["inputs"] != {
            "fold": f,
            "plan": plan["source_plan"],
            "parent": parent_decision["chosen_sha256"]["simulated"],
        }:
            raise ValueError(
                "Preliminary profile or parent belongs to another experiment"
            )
        prop = nomination["value"]
        if sorted(prop["fit_ids"]) != split["fit_ids"]:
            raise ValueError("Profile must use its assigned fitting events")
        traces = {
            k: allocation.allocate(prop, width=WIDTH, policy=v)
            for k, v in POLICIES.items()
        }
        # This explicit comparator tests both hypotheses from the earlier conditional
        # two-meal fit using freshly fitted parameters for each autonomous parent.
        nominated = {k: v["selected"] for k, v in traces.items()}
        nominated["two_hypotheses"] = [k for k in NAMED if k in prop["generated"]]
        entries[f] = {
            "nomination": nomination["artifact_sha256"],
            "allocations": nominated,
            "traces": traces,
        }
    return sealed_write(
        root / "allocations.json", {"plan": plan["artifact_sha256"], "folds": entries}
    )


def decide_fold(
    fold: str, *, root: Path, plan: dict, allocations: dict, rows: dict
) -> dict:
    """Refit only allocated arms and select using four separate whole schedules."""
    split = plan["panels"][fold]
    fit, select = permitted_rows(rows, split)
    source_plan = sealed_read(prior.DEFAULT / "plan.json")
    parent_dec, parents = prior.prior.selection_models(
        prior.last.SOURCE, fold, source_plan
    )
    parent = parents["simulated_parent"]
    ref = sealed_read(prior.last.REFERENCE / "decisions" / f"{fold}.json")
    if ref["artifact_sha256"] != source_plan["reference_decisions"][fold]:
        raise ValueError("Legacy selection reference changed")
    legacy = ref["selection"][prior.prior.old.prior.primary.OLD]
    entry = allocations["folds"][fold]
    candidates = sealed_read(prior.DEFAULT / "nominations" / f"{fold}.json")
    if candidates["artifact_sha256"] != entry["nomination"]:
        raise ValueError("Fit inputs changed after allocation")
    arms = entry["allocations"]
    identity = {
        "plan": plan["artifact_sha256"],
        "allocations": allocations["artifact_sha256"],
        "fold": fold,
        "parent": parent_dec["chosen_sha256"]["simulated"],
    }
    endpoints, fits = {"parent": parent}, {}
    for arm in sorted({"linear"}.union(*arms.values())):
        fit_record = prior.prior.old.cached(
            root / "fits" / fold / f"{arm}.json",
            identity | {"arm": arm},
            partial(
                prior.engine.fit,
                parent,
                fit,
                candidates["value"]["candidates"][arm],
                budget=plan["budget"],
            ),
        )
        ep = fit_record["value"]
        if (
            ep["revision_id"] != arm
            or sorted(ep["fit_ids"]) != split["fit_ids"]
            or ep["budget"] != plan["budget"]
            or not 2 <= ep["nfev"] <= ep["budget"]
        ):
            raise ValueError("Invalid fit receipt for allocated model")
        endpoints[arm] = ep
        fits[arm] = {k: ep[k] for k in ("strength", "status", "nfev", "budget")}
        fits[arm]["artifact_sha256"] = fit_record["artifact_sha256"]
    costs = {}
    for policy, names in arms.items():
        costs[policy] = {
            "nonlinear_fits": len(names),
            "fit_ceiling": plan["budget"] * (1 + len(names)),
            "nfev": sum(fits[arm]["nfev"] for arm in ["linear", *names]),
        }
    decisions = {}
    for factor, prefix in ((1, ""), (4, "fine_")):
        evidence = prior.selection_evidence(
            endpoints,
            select,
            list(select),
            parent_dec["variances"],
            legacy,
            factor=factor,
        )
        decisions[prefix + "choices"] = {
            k: prior.policy.select(evidence, ["linear", *names], incumbent="parent")
            for k, names in arms.items()
        }
        decisions[prefix + "selection"] = evidence
    return sealed_write(
        root / "decisions" / f"{fold}.json",
        identity
        | split
        | decisions
        | {
            "fits": fits,
            "allocations": arms,
            "allocation_digest": allocations["artifact_sha256"],
            "costs": costs,
            "variances": parent_dec["variances"],
        },
    )


def assess(root: Path, plan: dict, choices: dict, rows: dict) -> dict:
    """Replay selected models after verifying the registered choices for every fold."""
    panels = plan["panels"]
    allocation_ledger = sealed_read(root / "allocations.json")
    if (
        set(choices["decisions"]) != set(panels)
        or choices["plan"] != plan["artifact_sha256"]
        or choices["allocations"] != allocation_ledger["artifact_sha256"]
        or allocation_ledger["plan"] != plan["artifact_sha256"]
    ):
        raise ValueError("Assessment requires locked choices for all folds")
    decisions = {f: sealed_read(root / "decisions" / f"{f}.json") for f in panels}
    for f, d in decisions.items():
        if (
            d["artifact_sha256"] != choices["decisions"][f]
            or d["fold"] != f
            or d["plan"] != choices["plan"]
            or d["allocation_digest"] != choices["allocations"]
            or d["allocations"] != allocation_ledger["folds"][f]["allocations"]
            or any(d[k] != v for k, v in panels[f].items())
            or set(d["choices"]) != set(plan["policies"])
        ):
            raise ValueError("Fold decision changed after selection")
    source_plan = sealed_read(prior.DEFAULT / "plan.json")
    events, changed = {}, {}
    for fold, d in decisions.items():
        p, parents = prior.prior.selection_models(prior.last.SOURCE, fold, source_plan)
        if p["chosen_sha256"]["simulated"] != d["parent"]:
            raise ValueError("Parent changed after selection")
        models = {"parent": parents["simulated_parent"]}
        selected = {v["chosen"] for v in d["choices"].values()}
        for arm in sorted(selected - {"parent"}):
            rec = sealed_read(root / "fits" / fold / f"{arm}.json")
            if rec["artifact_sha256"] != d["fits"][arm]["artifact_sha256"]:
                raise ValueError("Selected coefficients changed")
            models[arm] = rec["value"]
        for i in d["assessment_ids"]:
            if i in events or i in d["fit_ids"] or i in d["selection_ids"]:
                raise ValueError("Overlapping assessment schedules")
            row = rows[i]
            event = {"fold": fold, "scores": {}, "fine_scores": {}}
            curves = {}
            for arm, ep in models.items():
                y, _, observed, detail = prior.score(ep, row, d["variances"])
                _, _, _, fine = prior.score(ep, row, d["variances"], 4)
                event["scores"][arm] = detail
                event["fine_scores"][arm] = fine
                event["observed"] = observed
                curves[arm] = {k: v.tolist() for k, v in y.items()}
                diff = {
                    k: [detail[k], fine[k]]
                    for k in prior.GUARDS
                    if detail[k] != fine[k]
                }
                if diff:
                    changed[f"{i}/{arm}"] = diff
            events[i] = event
            sealed_write(
                root / "curves" / f"{i}.json",
                {
                    "choices": choices["artifact_sha256"],
                    "event": i,
                    "time": row["time"],
                    "observed": row["targets"],
                    "inputs": row["inputs"],
                    "predicted": curves,
                },
            )
    if set(events) != set(rows):
        raise ValueError("Omitted folds did not cover the complete training set")
    ode = prior.prior.old.prior.engine.base.ode
    groups = {
        i: "infusion"
        if any(r["inputs"][ode.INFUSION])
        else "meal_only"
        if any(r["inputs"][ode.MEAL])
        else "no_meal"
        for i, r in rows.items()
    }
    return sealed_write(
        root / "summary.json",
        {
            "protocol": PROTOCOL,
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "groups": groups,
            "policies": plan["policies"],
            "events": events,
            "grid_changed_checks": changed,
            "test_accessed": False,
            "official_validation_accessed": False,
        },
    )


def run(root: Path, budget: int = prior.last.BUDGET, workers: int = 4) -> dict:
    """Freeze the experiment and all allocations before fitting."""
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Use one to four workers")
    rows = prior.prior.old.prior.primary.prior.base.load_rows()
    plan = plan_trial(root, rows, budget)
    allocations = allocate_folds(root, plan)
    fn = partial(decide_fold, root=root, plan=plan, allocations=allocations, rows=rows)
    folds = list(plan["panels"])
    if workers == 1:
        decisions = [fn(f) for f in folds]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            decisions = list(pool.map(fn, folds))
    choices = sealed_write(
        root / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "allocations": allocations["artifact_sha256"],
            "decisions": {d["fold"]: d["artifact_sha256"] for d in decisions},
        },
    )
    return assess(root, plan, choices, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--budget", type=int, default=prior.last.BUDGET)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.output):
        print(run(args.output, args.budget, args.workers)["artifact_sha256"])
