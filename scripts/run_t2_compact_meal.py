"""Search for a compact meal response across training intervention schedules."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_curve_guard as previous

capacity = previous.capacity
prior = capacity.prior
DEFAULT = previous.DEFAULT.parent / "t2-compact-meal-20261201"
SIZES = (4, 8, 12, 24, 48)
NAMES = tuple(f"compact{size}" for size in SIZES)
OPTIONS = ("parent", *NAMES, "guarded96")
CONTROLS = {
    "fixed96": "fixed96",
    "capacity_selected": "capacity_selected",
    "prior_selected": "selected",
}
TOL = 1e-12


def measure(row: dict, pred: dict, var: dict) -> dict:
    """Check every prominent insulin peak on single and split meal schedules."""
    score = previous.measure(row, pred, var)
    complete = peaks = None
    if score["meal_count"]:
        actual, fitted = (score["prominent_peaks"][k] for k in ("observed", "forecast"))
        peaks = len(actual) == len(fitted) and all(
            abs(a - b) <= capacity.audit.TIMING_MIN
            for a, b in zip(actual, fitted, strict=True)
        )
        complete = peaks and all(score["checks"].values())
    return score | {"all_prominent_peaks": peaks, "complete_with_peaks": complete}


def aggregate(events: dict) -> dict:
    """Summarize the prior checklist plus peak recovery on every meal event."""
    return previous.aggregate(events) | {
        "all_prominent_peaks": sorted(
            i for i, v in events.items() if v["all_prominent_peaks"]
        ),
        "complete_with_peaks": sorted(
            i for i, v in events.items() if v["complete_with_peaks"]
        ),
        "event_nmse": {i: v["nmse"] for i, v in sorted(events.items())},
    }


def predict(name: str, model: dict, inputs: dict) -> dict:
    if name in ("parent", "guarded96"):
        return previous.forecast(name, model, inputs)
    from scripts import t2_compact_meal_response as compact

    if name not in NAMES:
        raise ValueError(f"Unknown compact family {name}")
    return compact.predict(model, prior.seq.forecast_inputs(inputs))


def paired_se(scores: dict, best: dict) -> float:
    """Paired empirical standard error of selection NMSE differences."""
    if not scores or scores.keys() != best.keys():
        raise ValueError("Expected matched selection schedules")
    d = [scores[k] - best[k] for k in sorted(scores)]
    return 0.0 if len(d) == 1 else float(np.std(d, ddof=1) / np.sqrt(len(d)))


def select(fit: dict, selection: dict, counts: dict, limit: float) -> dict:
    """Choose minimal passing complexity; return a marked fallback on failure."""
    failures, quality, complete = {}, {}, []
    for n in counts:
        failures[n] = [
            f"{r}.{k}"
            for r, scores in (("fit", fit), ("selection", selection))
            for k in prior.base.TARGETS
            if scores[n]["target_nmse"][k] > scores["parent"]["target_nmse"][k] + TOL
        ]
        s = selection[n]
        full = all(
            len(m["complete_with_peaks"]) == m["meal_events"] > 0 for m in (fit[n], s)
        )
        if (
            not failures[n]
            and full
            and fit[n]["max_insulin_error"] <= limit + previous.MAX_TOL
        ):
            complete.append(n)
        individual = sum(v["matched"] for v in s["checks"].values())
        # Only single-meal peaks are absent from the original checklist.
        individual += (
            len(s["all_prominent_peaks"]) - s["checks"]["split_peaks"]["matched"]
        )
        quality[n] = (len(s["complete_with_peaks"]), individual)
    eligible = [n for n in counts if not failures[n]]
    if not eligible:
        raise ValueError("Missing target-protected parent")
    if complete:
        finalists = complete
        status = "all_requirements_met"
    else:
        peak_quality = max(quality[n] for n in eligible)
        tied = [n for n in eligible if quality[n] == peak_quality]
        best = min(tied, key=lambda n: selection[n]["nmse"])
        finalists = [
            n
            for n in tied
            if selection[n]["nmse"]
            <= selection[best]["nmse"]
            + paired_se(selection[n]["event_nmse"], selection[best]["event_nmse"])
            + TOL
        ]
        status = "best_effort"
    winner = min(finalists, key=lambda n: (counts[n], selection[n]["nmse"], n))
    return {
        "selected": winner,
        "selection_status": status,
        "guard_failures": failures,
        "full_qualifiers": complete,
        "finalists": finalists,
        "selection_quality": {n: list(q) for n, q in quality.items()},
    }


def register(root: Path, dest: Path, rows: dict) -> tuple[dict, dict]:
    """Register sources, roles, complexity and selection before fitting."""
    from scripts import t2_compact_meal_response as compact

    archived = sealed_read(root / "plan.json")
    locks = sealed_read(root / "choices.json")
    panels = prior.panels(set(rows)) | {
        "full": {r + "_ids": sorted(rows) for r in ("fit", "selection", "assessment")}
    }
    if (
        archived["training"] != content_sha256(rows)
        or archived["panels"] != panels
        or locks["plan"] != archived["artifact_sha256"]
        or set(locks["folds"]) != set(panels)
        or tuple(compact.SIZES) != SIZES
    ):
        raise ValueError("Changed fitting cohort, archived choice, or registered sizes")
    code = [
        Path(mod.__file__)
        for mod in (
            compact,
            previous,
            capacity,
            capacity.local,
            capacity.audit,
            prior,
            capacity.local.hist,
        )
    ]
    code.append(Path(__file__))
    return sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-compact-meal-1",
            "prior_plan": archived["artifact_sha256"],
            "prior_choices": locks["artifact_sha256"],
            "panels": panels,
            "training": archived["training"],
            "code": {p.name: prior.seq.metrics.prior._hash(p) for p in code},
            "sizes": list(SIZES),
            "options": list(OPTIONS),
            "comparators": CONTROLS,
            "complexity": "Shared response coefficients beyond the parent.",
            "target": (
                "Match the complete insulin checklist and all prominent peaks per meal "
                "on fit and selection. Require fit max insulin error at most fixed96's "
                "and each target NMSE at most the parent's on both cohorts. "
                "Choose the fewest fitted coefficients, then lower "
                "selection NMSE, then lexical name."
            ),
            "fallback": (
                "If the target is unmet, protect all target NMSEs and maximize the "
                "selection count of complete meals, then individual checks. Among "
                "remaining candidates within one paired empirical standard error of "
                "the lowest selection NMSE, choose the fewest coefficients. This "
                "standard error is a preference for simpler fits on near ties."
            ),
            "interpretation": (
                "Freeze all fold choices before computing outer evidence. The full "
                "fit uses the same data for fit and choice. These training folds "
                "were reused for development."
            ),
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    ), locks


def fit_panel(key, root, dest, rows, plan, locks):
    from scripts import t2_compact_meal_response as compact

    roles = plan["panels"][key]
    old = previous.previous.older(
        root / "decisions" / f"{key}.json", locks["folds"][key]
    )
    if old["identity"]["plan"] != plan["prior_plan"] or any(
        old[k] != v for k, v in roles.items()
    ):
        raise ValueError("Previous selection references another panel")
    source = previous.previous.older(
        root / "fits" / key / "guarded96.json", old["identity"]["fit"]
    )
    guard = source["value"]
    parent = guard["reference"]
    if set(parent["parent"]["fit_ids"]) != set(roles["fit_ids"]) or set(
        guard["fit_ids"]
    ) != set(roles["fit_ids"]):
        raise ValueError("Previous models used different fitting schedules")
    models = {"parent": parent, "guarded96": guard}
    ids = {"parent": content_sha256(parent), "guarded96": source["artifact_sha256"]}
    counts = {
        "parent": 0,
        "guarded96": old["fitted_response_coefficients"]
        + old["extra_interaction_coefficients"],
    }
    work = {}
    fitrows = [rows[k] for k in roles["fit_ids"]]
    for name, size in zip(NAMES, SIZES, strict=True):
        record = prior.cached(
            dest / "fits" / key / f"{name}.json",
            {"plan": plan["artifact_sha256"], "parent": ids["parent"], "size": size},
            lambda size=size: compact.fit(parent, fitrows, size),
        )
        model = record["value"]
        count = model["coefficient_count"]
        if (
            set(model["fit_ids"]) != set(roles["fit_ids"])
            or type(count) is not int
            or count < 0
            or count > 2 * size
        ):
            raise ValueError("Unexpected compact model fitting population or capacity")
        models[name], ids[name], counts[name] = model, record["artifact_sha256"], count
        work[name] = model["fit_work"]
    filename = dest / "decisions" / f"{key}.json"
    if filename.exists():
        lock = sealed_read(filename)
        if lock["plan"] != plan["artifact_sha256"] or lock["identity"] != ids:
            raise ValueError("Frozen fitted families changed")
        return models, lock
    var = old["variances"]
    metrics = {}
    for role in ("fit", "selection"):
        if role == "selection" and roles["fit_ids"] == roles["selection_ids"]:
            metrics[role] = metrics["fit"]
        else:
            metrics[role] = {
                n: aggregate(
                    {
                        i: measure(rows[i], predict(n, models[n], rows[i]), var)
                        for i in roles[role + "_ids"]
                    }
                )
                for n in OPTIONS
            }
    rule = select(metrics["fit"], metrics["selection"], counts, old["fit_cap"])
    return models, sealed_write(
        filename,
        {
            "plan": plan["artifact_sha256"],
            "identity": ids,
            "endpoints": {n: content_sha256(ep) for n, ep in models.items()},
            "panel": key,
            **roles,
            **rule,
            "complexity": counts,
            "variances": var,
            "fit_cap": old["fit_cap"],
            "fit_metrics": metrics["fit"],
            "selection_metrics": metrics["selection"],
            "fit_work": work,
        },
    )


def assess(root, dest, rows, summary, models, decisions, lock, role):
    events, hashes = {}, {}
    for i, row in sorted(rows.items()):
        old = previous.previous.older(
            root / "curves" / role / f"{i}.json", summary["curves"][role][i]
        )
        key = old["fold"]
        if (
            i not in decisions[key]["assessment_ids"]
            or old["role"] != role
            or old["observed"] != row["targets"]
            or old["inputs"] != row["inputs"]
            or old["variances"] != decisions[key]["variances"]
        ):
            raise ValueError(
                "Archived assessment event differs from the registered event"
            )
        identity = {
            "prior_curve": old["artifact_sha256"],
            "choices": lock["artifact_sha256"],
        }
        path = dest / "curves" / role / f"{i}.json"
        selected = decisions[key]["selected"]
        if path.exists():
            curve = sealed_read(path)
            if curve["identity"] != identity:
                raise ValueError("Forecast was made from different decisions")
        else:
            pred = {n: old["predictions"][k] for n, k in CONTROLS.items()}
            pred.update({n: old["predictions"][n] for n in ("parent", "guarded96")})
            for n in NAMES:
                pred[n] = {
                    k: v.tolist() for k, v in predict(n, models[key][n], row).items()
                }
            pred["selected"] = pred[selected]
            curve = sealed_write(
                path,
                {
                    **{
                        k: old[k]
                        for k in (
                            "time",
                            "observed",
                            "inputs",
                            "variances",
                            "role",
                            "fold",
                            "event",
                        )
                    },
                    "selected": selected,
                    "predictions": pred,
                    "identity": identity,
                },
            )
        hashes[i] = curve["artifact_sha256"]
        for n, pred in curve["predictions"].items():
            events.setdefault(n, {})[i] = measure(row, pred, old["variances"])

    def meal_only(i):
        return not np.any(rows[i]["inputs"][prior.base.INFUSION])

    arms = {}
    for n, ledger in events.items():
        meals = {i: v for i, v in ledger.items() if v["meal_count"]}
        arms[n] = {
            "metrics": aggregate(ledger),
            "events": ledger,
            "meal_all": aggregate(meals),
            "meal_only": aggregate({i: v for i, v in meals.items() if meal_only(i)}),
        }
    return hashes, arms


def run(root: Path, dest: Path) -> dict:
    rows = prior.base.load_rows()
    plan, locks = register(root, dest, rows)
    models, decisions = {}, {}
    for k in plan["panels"]:
        models[k], decisions[k] = fit_panel(k, root, dest, rows, plan, locks)
    lock = sealed_write(
        dest / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "folds": {k: d["artifact_sha256"] for k, d in decisions.items()},
        },
    )
    winner = decisions["full"]["selected"]
    exported = sealed_write(
        dest / "model.json",
        {
            "plan": plan["artifact_sha256"],
            "choices": lock["artifact_sha256"],
            "family": winner,
            "endpoint": models["full"][winner],
            "coefficient_count": decisions["full"]["complexity"][winner],
        },
    )
    # Evaluation is the only step that reads archived assessment scores/curves.
    original = sealed_read(root / "summary.json")
    if (
        original["decisions"] != locks["artifact_sha256"]
        or original["plan"] != plan["prior_plan"]
    ):
        raise ValueError("Archived assessments belong to different decisions")
    hashes, roles = {}, {}
    for role in ("assessment", "full"):
        hashes[role], roles[role] = assess(
            root, dest, rows, original, models, decisions, lock, role
        )
    minimum_split = {}
    for role, arms in roles.items():
        minimum_split[role] = [
            n
            for n in OPTIONS
            if len(arms[n]["metrics"]["complete_with_peaks"])
            == arms[n]["metrics"]["meal_events"]
        ]
    return sealed_write(
        dest / "summary.json",
        {
            "plan": plan["artifact_sha256"],
            "decisions": lock["artifact_sha256"],
            "model": exported["artifact_sha256"],
            "folds": decisions,
            "curves": hashes,
            **roles,
            "families_matching_every_meal": minimum_split,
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
        result = run(args.source, args.output)
    print(
        {k: (d["selected"], d["selection_status"]) for k, d in result["folds"].items()}
    )
