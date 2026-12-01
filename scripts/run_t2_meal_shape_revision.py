"""Compare meal pulse revisions after the first training-only schedule experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_history_revision as prior
from scripts import t2_meal_shape_audit as shape

DEFAULT = prior.DEFAULT.parent / "t2-meal-shape-revision-20261201"
PULSES = ("pulse_history", "protected_pulse_history", "protected_pulse_recovery")
NEW = (*PULSES, "meal_feedback")
OPTIONS = ("parent", *NEW)
COMPARATORS = ("history_joint", "previous_selected")
ROLES = ("assessment", "full")


def older(path: Path, digest: str) -> dict:
    """Authenticate each inherited receipt against its campaign."""
    result = sealed_read(path)
    if result["artifact_sha256"] != digest:
        raise ValueError(f"Changed first-round artifact: {path}")
    return result


def register(root: Path, dest: Path, rows: dict) -> tuple[dict, dict]:
    from scripts import t2_meal_shape_fits as model
    from scripts import t2_meal_state_feedback as feedback

    summary = sealed_read(root / "summary.json")
    source_plan = older(root / "plan.json", summary["plan"])
    freeze = older(root / "choices.json", summary["decisions"])
    if (
        source_plan["training_sha256"] != content_sha256(rows)
        or source_plan["panels"] != prior.panels(set(rows))
        or freeze["plan"] != summary["plan"]
        or freeze["decisions"]
        != {k: d["artifact_sha256"] for k, d in summary["folds"].items()}
        or tuple(model.FAMILIES) != PULSES
    ):
        raise ValueError("Unexpected training population, folds or families")
    panels = source_plan["panels"] | {
        "full": {k + "_ids": sorted(rows) for k in ("fit", "selection", "assessment")}
    }
    for key, role_ids in panels.items():
        if any(summary["folds"][key][k] != v for k, v in role_ids.items()):
            raise ValueError("First-round decision references different training roles")
    parent_source = sealed_read(prior.seq.DEFAULT / "model.json")
    if prior.plan_for(rows, parent_source) != {
        k: v for k, v in source_plan.items() if k != "artifact_sha256"
    }:
        raise ValueError("First-round predictor, fitting code or source changed")
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-adaptive-meal-shape-1",
            "prior_summary": summary["artifact_sha256"],
            "prior_choices": freeze["artifact_sha256"],
            "training_sha256": source_plan["training_sha256"],
            "code": {
                p.name: prior.seq.metrics.prior._hash(p)
                for p in (
                    Path(__file__),
                    Path(shape.__file__),
                    Path(model.__file__),
                    Path(feedback.__file__),
                )
            },
            "panels": panels,
            "families": list(OPTIONS),
            "comparators": list(COMPARATORS),
            "budget_per_new_fit": prior.BUDGET,
            "selection": (
                "Require each target and mean NMSE to be no worse than the parent on "
                "fitting and selection events within 1e-12. Minimize the first-round "
                "shape loss on the selection events, with family order breaking ties."
            ),
            "secondary_and_recovery": (
                "Audit the frozen split-peak count and +/-10 minute timing criterion, "
                "prominence 10 pmol/L; final-hour change and final-level errors."
            ),
            "interpretation": (
                "The adaptive family design used first-round training residuals and "
                "all-training shape pilots. The rotation reuses these schedules. "
                "Full-cohort replay is descriptive."
            ),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    return summary, plan


def select(fit: dict, selection: dict, sd: float) -> dict:
    """Require a matched feasible fit and selection result before advancing a family."""
    loss = {
        n: prior.seq.metrics.meal.selection_score(selection[n], sd) for n in OPTIONS
    }
    rejected = {}
    for name in OPTIONS:
        problems = []
        for role, panel in (("fit", fit), ("selection", selection)):
            ref, score = panel["parent"], panel[name]
            for target in prior.base.TARGETS:
                if score["target_nmse"][target] > ref["target_nmse"][target] + 1e-12:
                    problems.append(f"{role}.{target}")
            if score["nmse"] > ref["nmse"] + 1e-12:
                problems.append(f"{role}.overall")
        rejected[name] = problems
    eligible = [n for n in OPTIONS if not rejected[n]]
    return {
        "selected": min(eligible, key=loss.__getitem__),
        "shape_score": loss,
        "guard_failures": rejected,
        "shape_only": min(loss, key=loss.__getitem__),
        "nmse_only": min(OPTIONS, key=lambda n: selection[n]["nmse"]),
    }


def predictions(name: str, model: dict, row: dict) -> dict:
    from scripts import t2_meal_shape_fits, t2_meal_state_feedback

    inputs = prior.seq.forecast_inputs(row)
    if name == "parent":
        return prior.seq.predict(model, inputs)
    predictor = (
        t2_meal_state_feedback.predict
        if name == "meal_feedback"
        else t2_meal_shape_fits.predict
    )
    return predictor(model, inputs)


def fit_family(name: str, parent: dict, fit: list[dict]) -> dict:
    from scripts import t2_meal_shape_fits, t2_meal_state_feedback

    if name == "meal_feedback":
        return t2_meal_state_feedback.fit(parent, fit, budget=prior.BUDGET)
    if name not in PULSES:
        raise ValueError(f"Unknown fit family {name}")
    return t2_meal_shape_fits.fit(parent, fit, name, budget=prior.BUDGET)


def event(row: dict, pred: dict, var: dict, basal: float) -> dict:
    """Apply unchanged NMSE, fasting, secondary-peak and recovery definitions."""
    return shape.shape_event(
        row["time"], row["inputs"][prior.base.MEAL], row["targets"], pred, var
    ) | prior.score_row(row, pred, var, basal)


def totals(scores: dict) -> dict:
    return prior.aggregate(scores) | shape.shape_summary(scores)


def verify_fit(endpoint: dict, ids: list[str], family: str) -> None:
    """Check shared fitting allowance including the nested recovery initialization."""
    if (
        endpoint["family"] != family
        or endpoint["fit_ids"] != ids
        or endpoint["budget"] != prior.BUDGET
        or not endpoint["qualified"]
        or not 0 < endpoint["nfev"] <= prior.BUDGET
    ):
        raise ValueError("Unqualified fit, different fitting cohort or allowance")
    if family == "protected_pulse_recovery" and (
        endpoint["warm_nfev"] + endpoint["recovery_nfev"] != endpoint["nfev"]
        or not 0 < endpoint["warm_nfev"] <= prior.BUDGET // 2
        or endpoint["recovery_nfev"] <= 0
    ):
        raise ValueError("Inconsistent recovery fit evaluation accounting")


def fit_panel(root: Path, dest: Path, key: str, rows: dict, original: dict, plan: dict):
    panel = plan["panels"][key]
    files = original["folds"][key]["endpoints"]
    parent = older(root / "parents" / f"{key}.json", files["parent"])["value"]
    fit = [rows[i] for i in panel["fit_ids"]]
    if set(parent["parent"]["fit_ids"]) != set(panel["fit_ids"]):
        raise ValueError("Parent fitted using different events")
    models, hashes = {"parent": parent}, {"parent": files["parent"]}
    for family in NEW:
        rec = prior.cached(
            dest / "fits" / key / f"{family}.json",
            {
                "plan": plan["artifact_sha256"],
                "parent": files["parent"],
                "family": family,
            },
            lambda f=family: fit_family(f, parent, fit),
        )
        endpoint = rec["value"]
        verify_fit(endpoint, panel["fit_ids"], family)
        models[family], hashes[family] = endpoint, rec["artifact_sha256"]
    var = {n: s**2 for n, s in parent["parent"]["scales"].items()}
    if var != original["folds"][key]["variances"]:
        raise ValueError("Different fitting scales")
    path = dest / "decisions" / f"{key}.json"
    if path.exists():
        decision = sealed_read(path)
        if (
            decision["endpoints"] != hashes
            or decision["plan"] != plan["artifact_sha256"]
        ):
            raise ValueError("Panel decisions no longer match fits")
        return models, decision
    metrics = {}
    for role in ("fit", "selection"):
        if role == "selection" and panel["selection_ids"] == panel["fit_ids"]:
            metrics[role] = metrics["fit"]
            continue
        metrics[role] = {
            n: totals(
                {
                    i: event(
                        rows[i],
                        predictions(n, ep, rows[i]),
                        var,
                        parent["parent"]["basal_level"],
                    )
                    for i in panel[role + "_ids"]
                }
            )
            for n, ep in models.items()
        }
    decision = select(metrics["fit"], metrics["selection"], var["I"] ** 0.5)
    return models, sealed_write(
        path,
        panel
        | decision
        | {
            "plan": plan["artifact_sha256"],
            "endpoints": hashes,
            "variances": var,
            "panel": key,
            "selection_metrics": metrics["selection"],
            "fit_metrics": metrics["fit"],
        },
    )


def assess(
    root: Path,
    dest: Path,
    role: str,
    rows: dict,
    previous: dict,
    frozen: dict,
    models: dict,
    fold: str,
) -> tuple[dict, dict]:
    """Reuse authenticated comparison forecasts and save every new forecast."""
    parent = models["parent"]["parent"]
    hashes = {}
    families = (*OPTIONS, *COMPARATORS, "selected")
    scores = {n: {} for n in families}
    for i in frozen["assessment_ids"]:
        old = older(root / "curves" / role / f"{i}.json", previous["curves"][role][i])
        if (
            old["fold"] != fold
            or old["event"] != i
            or old["variances"] != frozen["variances"]
        ):
            raise ValueError("Wrong event, fold or scale in inherited forecast")
        row = rows[i]
        if (
            old["observed"] != row["targets"]
            or old["time"] != row["time"]
            or old["inputs"] != row["inputs"]
        ):
            raise ValueError("Inherited curve disagrees with training data")
        identity = {
            "prior_curve": old["artifact_sha256"],
            "decision": frozen["artifact_sha256"],
        }
        path = dest / "curves" / role / f"{i}.json"
        if path.exists():
            curve = sealed_read(path)
            if curve["identity"] != identity:
                raise ValueError("Previous curve records different decision")
        else:
            pred = {
                n: old["predictions"][k]
                for n, k in (
                    ("parent", "parent"),
                    ("history_joint", "history_joint"),
                    ("previous_selected", "selected"),
                )
            }
            for n in NEW:
                pred[n] = {
                    k: np.asarray(a).tolist()
                    for k, a in predictions(n, models[n], row).items()
                }
            pred["selected"] = pred[frozen["selected"]]
            curve = sealed_write(
                path,
                {
                    **{
                        k: old[k]
                        for k in (
                            "event",
                            "fold",
                            "role",
                            "variances",
                            "time",
                            "observed",
                            "inputs",
                        )
                    },
                    "identity": identity,
                    "selected": frozen["selected"],
                    "predictions": pred,
                },
            )
        hashes[i] = curve["artifact_sha256"]
        for n in families:
            scores[n][i] = event(
                row, curve["predictions"][n], curve["variances"], parent["basal_level"]
            )
    return hashes, scores


def run(root: Path, dest: Path) -> dict:
    """Freeze fits and choices before scoring held-out and descriptive forecasts."""
    rows = prior.base.load_rows()
    previous, plan = register(root, dest, rows)
    folds, models = {}, {}
    for k in plan["panels"]:
        models[k], folds[k] = fit_panel(root, dest, k, rows, previous, plan)
    choices = sealed_write(
        dest / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": {k: v["artifact_sha256"] for k, v in folds.items()},
        },
    )
    curves, result = {}, {}
    for role in ROLES:
        keys = ["full"] if role == "full" else [n for n in folds if n != "full"]
        curves[role], combined = {}, {}
        for k in keys:
            ids, scores = assess(
                root, dest, role, rows, previous, folds[k], models[k], k
            )
            if set(ids) & set(curves[role]):
                raise ValueError("Repeated evaluation event")
            curves[role].update(ids)
            for family, scores_by_id in scores.items():
                combined.setdefault(family, {}).update(scores_by_id)
        if set(curves[role]) != set(rows):
            raise ValueError("Incomplete training assessment")
        result[role] = {
            n: {"metrics": totals(v), "events": v} for n, v in combined.items()
        }
    winner = folds["full"]["selected"]
    exported = sealed_write(
        dest / "model.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": choices["artifact_sha256"],
            "family": winner,
            "endpoint": models["full"][winner],
        },
    )
    return sealed_write(
        dest / "summary.json",
        {
            "protocol": plan["protocol"],
            "plan": plan["artifact_sha256"],
            "decisions": choices["artifact_sha256"],
            "model": exported["artifact_sha256"],
            "curves": curves,
            "folds": folds,
            **result,
            "adaptive_training_reuse": True,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=prior.DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.source, args.output)
    print(
        json.dumps(
            {
                role: {n: v["metrics"]["nmse"] for n, v in result[role].items()}
                for role in ROLES
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
