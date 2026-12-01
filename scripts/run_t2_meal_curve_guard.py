"""Evaluate a sampled whole-insulin-curve constraint on frozen T2 training panels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_constrained_recovery as previous

capacity = previous.capacity
DEFAULT = previous.DEFAULT.parent / "t2-meal-curve-guard-20261201"
NEW = ("guarded_fixed_only", "guarded96")
NAME_MAP = {"parent": "parent", "fixed96": "fixed96", "constrained96": "guarded96"}
MAX_TOL = 1e-7


def measure(row: dict, pred: dict, var: dict) -> dict:
    record = capacity.measure(row, pred, var)
    error = np.abs(np.subtract(pred["I"], row["targets"]["I"]))
    j = int(np.argmax(error))
    return record | {
        "max_insulin_error": float(error[j]),
        "max_insulin_time": row["time"][j],
    }


def aggregate(events: dict) -> dict:
    worst = max(sorted(events), key=lambda k: events[k]["max_insulin_error"])
    return capacity.audit.shape_summary(events) | {
        "max_insulin_error": events[worst]["max_insulin_error"],
        "max_insulin_event": worst,
        "max_insulin_time": events[worst]["max_insulin_time"],
    }


def select(scores: dict, sd: float) -> dict:
    """Reuse the earlier all-target protections and event/feature ranking."""
    remapped = {
        r: {k: v[name] for k, name in NAME_MAP.items()} for r, v in scores.items()
    }
    result = previous.select(remapped, sd)
    for field in ("selected", "shape_only", "nmse_only"):
        result[field] = NAME_MAP[result[field]]
    for field in ("guard_failures", "shape_score"):
        result[field] = {NAME_MAP[n]: x for n, x in result[field].items()}
    return result


def check_cap(fit: dict) -> float:
    """A successful guarded fit must retain the unmodified law's sampled maximum."""
    limit = fit["fixed96"]["max_insulin_error"]
    for n in NEW:
        if fit[n]["max_insulin_error"] > limit + MAX_TOL:
            raise ValueError(f"{n} exceeds fitting-cohort maximum")
    return limit


def forecast(name: str, ep: dict, row: dict) -> dict:
    from scripts import t2_meal_curve_guard as guard

    if name == "guarded96":
        return guard.predict(ep, capacity.prior.seq.forecast_inputs(row))
    return capacity.forecast("parent" if name == "parent" else "96", ep, row)


def prepare_panel(key, root, dest, rows, plan, s1, s2):
    from scripts import t2_meal_curve_guard as guard

    roles = plan["panels"][key]
    d = s2["folds"][key]
    receipt = previous.older(
        root / "fits" / key / "constrained96.json", d["identity"]["fit"]
    )
    source = previous.older(
        capacity.DEFAULT / "fits" / key / "96.json", receipt["inputs"]["original"]
    )
    if (
        d["identity"]["plan"] != s2["plan"]
        or receipt["inputs"]["plan"] != s2["plan"]
        or source["inputs"]["plan"] != s1["plan"]
    ):
        raise ValueError("Prior panel source changed")
    fixed = source["value"]
    fitrows = [rows[i] for i in roles["fit_ids"]]
    previous.check_fixed(fixed, receipt["value"], roles["fit_ids"])
    c = capacity.prior.cached(
        dest / "fits" / key / "guarded96.json",
        {"plan": plan["artifact_sha256"], "fixed": source["artifact_sha256"]},
        lambda: guard.fit(fixed, fitrows),
    )
    calibrated = c["value"]
    models = {
        "parent": fixed["reference"],
        "fixed96": fixed,
        "constrained96": receipt["value"],
        "guarded_fixed_only": guard.fixed_endpoint(calibrated),
        "guarded96": calibrated,
    }
    for n in NEW:
        ep = models[n]
        if any(
            ep[k] != fixed[k]
            for k in ("fit_ids", "reference", "centers", "scale", "width", "size")
        ) or any(len(ep[k]) != len(fixed[k]) for k in ("alpha", "beta")):
            raise ValueError("Frozen fit or source geometry changed")
    extra = len(calibrated.get("meal_infusion_coefficients", []))
    if (
        extra not in (0, 3)
        or "meal_infusion_coefficients" in models["guarded_fixed_only"]
    ):
        raise ValueError("Unexpected input-interaction complexity")
    audit = calibrated["curve_guard_audit"]
    var = d["variances"]
    dep = {
        "plan": plan["artifact_sha256"],
        "fit": c["artifact_sha256"],
        "previous": receipt["artifact_sha256"],
    }
    path = dest / "decisions" / f"{key}.json"
    if path.exists():
        dec = sealed_read(path)
        if dec["identity"] != dep:
            raise ValueError("Decision dependencies differ")
        return models, dec
    metrics = {}
    for role in ("fit", "selection"):
        if role == "selection" and roles["fit_ids"] == roles["selection_ids"]:
            metrics[role] = metrics["fit"]
            continue
        metrics[role] = {
            n: aggregate(
                {
                    i: measure(rows[i], forecast(n, ep, rows[i]), var)
                    for i in roles[role + "_ids"]
                }
            )
            for n, ep in models.items()
        }
    cap = check_cap(metrics["fit"])
    dec = select(metrics, var["I"] ** 0.5)
    return models, sealed_write(
        path,
        roles
        | dec
        | {
            "identity": dep,
            "variances": var,
            "panel": key,
            "fit_cap": cap,
            "fitted_response_coefficients": len(fixed["alpha"]) + len(fixed["beta"]),
            "extra_interaction_coefficients": extra,
            "selected_fit_family": audit["selected_family"],
            "calibration_changed": audit["selected_changes"],
            "attempted_branches": list(audit["branches"]),
            "fit_work": {
                n: {
                    k: b[k]
                    for k in (
                        "gauss_newton_solves",
                        "projection_iterations",
                        "conditional_disposal_solves",
                    )
                }
                for n, b in audit["branches"].items()
            },
            "fit_metrics": metrics["fit"],
            "selection_metrics": metrics["selection"],
        },
    )


def run(root: Path, dest: Path) -> dict:
    from scripts import t2_meal_curve_guard as guard

    rows = capacity.prior.base.load_rows()
    s2 = sealed_read(root / "summary.json")
    plan2 = previous.older(root / "plan.json", s2["plan"])
    s1 = previous.older(capacity.DEFAULT / "summary.json", plan2["prior_summary"])
    panels = plan2["panels"]
    if plan2["training"] != content_sha256(rows) or capacity.prior.panels(
        set(rows)
    ) != {k: v for k, v in panels.items() if k != "full"}:
        raise ValueError("Training cohort changed")
    sources = [Path(__file__), Path(guard.__file__), Path(previous.__file__)]
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-training-curve-guard-1",
            "source": s2["artifact_sha256"],
            "training": plan2["training"],
            "panels": panels,
            "code": {
                p.name: capacity.prior.seq.metrics.prior._hash(p) for p in sources
            },
            "pointwise_guard": (
                "Maximum sampled absolute insulin error on the fitting cohort must "
                "be no worse than the fixed96 model on those same events."
            ),
            "selection": plan2["selection"],
            "optional_extension": (
                "One meal-infusion interaction with up to three shared coefficients."
            ),
            "adaptive_training_reuse": True,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    models, folds = {}, {}
    for k in panels:
        models[k], folds[k] = prepare_panel(k, root, dest, rows, plan, s1, s2)
    lock = sealed_write(
        dest / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "folds": {k: v["artifact_sha256"] for k, v in folds.items()},
        },
    )
    winner = folds["full"]["selected"]
    exported = sealed_write(
        dest / "model.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "family": winner,
            "endpoint": models["full"][winner],
        },
    )
    curves, roles = {}, {}
    for role in ("assessment", "full"):
        events, curves[role] = {}, {}
        for i in sorted(rows):
            old = previous.older(
                root / "curves" / role / f"{i}.json", s2["curves"][role][i]
            )
            key = old["fold"]
            if (
                i not in folds[key]["assessment_ids"]
                or old["role"] != role
                or old["observed"] != rows[i]["targets"]
            ):
                raise ValueError("Earlier curve event mismatch")
            identity = {
                "previous": old["artifact_sha256"],
                "choices": lock["artifact_sha256"],
            }
            path = dest / "curves" / role / f"{i}.json"
            if path.exists():
                curve = sealed_read(path)
                if curve["identity"] != identity:
                    raise ValueError("Changed evaluated fit")
            else:
                pred = dict(old["predictions"])
                for name in NEW:
                    pred[name] = {
                        k: a.tolist()
                        for k, a in forecast(name, models[key][name], rows[i]).items()
                    }
                pred["selected"] = pred[folds[key]["selected"]]
                curve = sealed_write(
                    path,
                    {
                        **{
                            k: old[k]
                            for k in (
                                "event",
                                "time",
                                "fold",
                                "role",
                                "observed",
                                "inputs",
                                "variances",
                            )
                        },
                        "identity": identity,
                        "selected": folds[key]["selected"],
                        "predictions": pred,
                    },
                )
            curves[role][i] = curve["artifact_sha256"]
            for n, p in curve["predictions"].items():
                events.setdefault(n, {})[i] = measure(rows[i], p, old["variances"])
        roles[role] = {
            n: {"events": e, "metrics": aggregate(e)} for n, e in events.items()
        }
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": lock["artifact_sha256"],
            "model": exported["artifact_sha256"],
            "curves": curves,
            "folds": folds,
            **roles,
            "official_validation_accessed": False,
            "test_accessed": False,
            "adaptive_training_reuse": True,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=previous.DEFAULT)
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    with _lock(args.output):
        summary = run(args.source, args.output)
    print({k: v["selected"] for k, v in summary["folds"].items()})
