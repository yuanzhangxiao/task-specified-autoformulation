"""Audit missed T2 nominations by fitting every generated form on the original folds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_witness_revision as main


def permitted_rows(rows: dict, split: dict) -> tuple[list[dict], dict]:
    """Expose only the fitting and selection events from one frozen split."""
    fit, select = split["fit_ids"], split["selection_ids"]
    ids = [*fit, *select]
    if (
        len(set(ids)) != len(ids)
        or not fit
        or not select
        or any(not k.startswith("train_") for k in ids)
        or set(ids) & set(split["assessment_ids"])
    ):
        raise ValueError("Require disjoint fitting, selection and omitted events")
    return [rows[k] for k in fit], {k: rows[k] for k in select}


def compare(evidence: dict, forms: list[str], advanced: list[str]) -> dict:
    """Count any screened-out form strictly admissible against each control."""
    outcomes = {}
    for control in ("parent", "linear"):
        out = main.policy.select(evidence, forms, incumbent=control)
        outcomes[control] = out | {
            "missed": [k for k in forms if k not in advanced and k in out["eligible"]]
        }
    return outcomes


def audit_fold(
    fold: str, *, root: Path, plan: dict, choices: dict, rows: dict, code: str
) -> dict:
    d = sealed_read(root / "decisions" / f"{fold}.json")
    n = sealed_read(root / "nominations" / f"{fold}.json")
    linear = sealed_read(root / "fits" / fold / "linear.json")
    ref = sealed_read(main.last.REFERENCE / "decisions" / f"{fold}.json")
    if (
        d["artifact_sha256"] != choices["decisions"][fold]
        or d["plan"] != plan["artifact_sha256"]
        or n["artifact_sha256"] != d["nomination"]
        or linear["artifact_sha256"] != d["fits"]["linear"]["artifact_sha256"]
        or ref["artifact_sha256"] != plan["reference_decisions"][fold]
        or any(d[k] != v for k, v in plan["panels"][fold].items())
    ):
        raise ValueError("Frozen choices, parent or training partitions changed")
    _, source = main.prior.selection_models(main.last.SOURCE, fold, plan)
    ep = source["simulated_parent"]
    fit, selection = permitted_rows(rows, d)
    models = {"parent": ep, "linear": linear["value"]}
    proposal = n["value"]
    forms = proposal["generated"]
    advanced = sorted(set(proposal["initial_selected"]) | set(proposal["selected"]))
    fits = {}
    for arm in forms:
        if arm in d["fits"]:
            rec = sealed_read(root / "fits" / fold / f"{arm}.json")
            if rec["artifact_sha256"] != d["fits"][arm]["artifact_sha256"]:
                raise ValueError("Original fit changed")
        else:
            rec = main.prior.old.cached(
                root / "screen-audit-fits" / fold / f"{arm}.json",
                {
                    "plan": plan["artifact_sha256"],
                    "nomination": n["artifact_sha256"],
                    "arm": arm,
                    "audit_code": code,
                },
                partial(
                    main.engine.fit,
                    ep,
                    fit,
                    proposal["candidates"][arm],
                    budget=plan["budget_per_fit"],
                ),
            )
        f = rec["value"]
        if (
            f["revision_id"] != arm
            or f["budget"] != plan["budget_per_fit"]
            or sorted(f["fit_ids"]) != d["fit_ids"]
            or not 2 <= f["nfev"] <= f["budget"]
        ):
            raise ValueError("Fit disagrees with predeclared arm, budget or cohort")
        fits[arm] = {
            k: f[k]
            for k in (
                "start_strength",
                "strength",
                "rank",
                "archived_rank",
                "nfev",
                "status",
            )
        }
        fits[arm]["artifact_sha256"] = rec["artifact_sha256"]
        models[arm] = f
    checks = {}
    for grid, factor in (("primary", 1), ("fine", 4)):
        scores = main.selection_evidence(
            models,
            selection,
            list(selection),
            d["variances"],
            ref["selection"][main.prior.old.prior.primary.OLD],
            factor=factor,
        )
        if any(scores[k] != d["evidence"][grid][k] for k in ("parent", "linear")):
            raise ValueError("Could not reproduce original selection controls")
        checks[grid] = {"decisions": compare(scores, forms, advanced), "scores": scores}
    return {
        "fit_ids": d["fit_ids"],
        "selection_ids": list(selection),
        "generated": forms,
        "advanced": advanced,
        "fits": fits,
        "selection": checks,
        "linear_receipt": linear["artifact_sha256"],
        "original_decision": d["artifact_sha256"],
    }


def run(root: Path, workers: int = 4) -> dict:
    """Audit screened-out forms on fitting and selection events only."""
    if not 1 <= workers <= 4:
        raise ValueError("Require one to four workers")
    plan = sealed_read(root / "plan.json")
    choices = sealed_read(root / "choices.json")
    rows = main.prior.old.prior.primary.prior.base.load_rows()
    expected = main.make_plan(rows, plan["budget_per_fit"], plan["width"])
    if (
        expected != {k: v for k, v in plan.items() if k != "artifact_sha256"}
        or choices["plan"] != plan["artifact_sha256"]
        or set(choices["decisions"]) != set(plan["panels"])
    ):
        raise ValueError("Different source experiment, code or data")
    code = sha256(Path(__file__).read_bytes()).hexdigest()
    task = partial(
        audit_fold, root=root, plan=plan, choices=choices, rows=rows, code=code
    )
    keys = list(plan["panels"])
    if workers == 1:
        folds = {f: task(f) for f in keys}
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            folds = dict(zip(keys, pool.map(task, keys), strict=True))
    totals = {
        g: {
            k: sum(
                len(f["selection"][g]["decisions"][k]["missed"]) for f in folds.values()
            )
            for k in ("parent", "linear")
        }
        for g in ("primary", "fine")
    }
    return sealed_write(
        root / "screen-audit.json",
        {
            "protocol": "t2-profile-screen-audit-1",
            "plan": plan["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "audit_code": code,
            "budget_per_fit": plan["budget_per_fit"],
            "generated": sum(len(f["generated"]) for f in folds.values()),
            "screened_out": sum(
                len(set(f["generated"]) - set(f["advanced"])) for f in folds.values()
            ),
            "missed_on_selection": totals,
            "folds": folds,
            "omitted_events_scored": 0,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=main.DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with _lock(args.root / "screen-audit-fits"):
        record = run(args.root, args.workers)
    print(record["missed_on_selection"])
