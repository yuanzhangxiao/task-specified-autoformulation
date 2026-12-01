"""Fit a single existing gain to the matched infusion contrast in public training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_curve_guard as guard_trial
from scripts import t2_meal_curve_guard as guard
from scripts import t2_meal_revision_fits as ode
from scripts import t2_meal_shape_audit as shape

DEFAULT = guard_trial.DEFAULT.parent / "t2-compact-meal-20261201"
REFERENCE = "train_003"
INFUSED = "train_015"


def matched_support(rows: dict) -> dict:
    """Verify common starting conditions and identify support for the rate contrast."""
    if any(not i.startswith("train_") for i in rows):
        raise ValueError("Require public training events only")
    a, b = (rows[i] for i in (REFERENCE, INFUSED))
    if (
        not np.array_equal(a["time"], b["time"])
        or not np.array_equal(a["inputs"][ode.MEAL], b["inputs"][ode.MEAL])
        or any(a["targets"][n][0] != b["targets"][n][0] for n in ode.TARGETS)
        or set(a["auxiliaries"]) != set(b["auxiliaries"])
        or any(
            a["auxiliaries"][n][0] != b["auxiliaries"][n][0] for n in a["auxiliaries"]
        )
        or a["covariates"] != b["covariates"]
    ):
        raise ValueError(
            "Require equal meals, times, initial observations and covariates"
        )
    positive, totals, rate_peaks = [], [], []
    for i, r in rows.items():
        t, u = (np.asarray(r["time"]), np.asarray(r["inputs"][ode.INFUSION]))
        if (
            u.shape != t.shape
            or len(t) < 2
            or not np.all(np.diff(t) > 0)
            or not np.isfinite([u, t]).all()
            or u.min() < 0
        ):
            raise ValueError("Invalid infusion trace")
        if u.max() > 0:
            positive.append(i)
        totals.append(float(np.trapezoid(u, t)))
        rate_peaks.append(float(u.max()))
    if positive != [INFUSED]:
        raise ValueError("Require exactly one infused training event")
    u = np.asarray(b["inputs"][ode.INFUSION])
    onset = max(0, int(np.flatnonzero(u > 0)[0]) - 1)
    return {
        "infused": INFUSED,
        "reference": REFERENCE,
        "events": len(rows),
        "infused_events": len(positive),
        "first_interval": onset,
        "largest_cumulative_dose_pmol_per_kg": max(totals),
        "largest_rate_pmol_per_kg_min": max(rate_peaks),
        "matched_meal_g": float(np.trapezoid(b["inputs"][ode.MEAL], b["time"])),
    }


def change_gain(model: dict, value: float) -> dict:
    """Return a nested model differing in one parameter of the existing insulin ODE."""
    ref = model["reference"]
    p = ref["parent"]
    return model | {
        "reference": ref
        | {"parent": p | {"parameters": p["parameters"] | {"i_infusion": value}}}
    }


def summarize(rows: dict, forecasts: dict, variances: dict) -> dict:
    scores = {
        i: shape.shape_event(
            r["time"], r["inputs"][ode.MEAL], r["targets"], forecasts[i], variances
        )
        for i, r in rows.items()
    }
    return {
        "metrics": shape.shape_summary(scores),
        "infused_event": scores[INFUSED],
        "strict_meals": [
            i
            for i, e in scores.items()
            if e["meal_count"] and all(e["checks"].values()) and peak_list_matches(e)
        ],
    }


def peak_list_matches(event: dict) -> bool:
    obs, pred = (event["prominent_peaks"][k] for k in ("observed", "forecast"))
    return len(obs) == len(pred) and all(
        abs(x - y) <= shape.TIMING_MIN for x, y in zip(obs, pred, strict=True)
    )


def read_pruned(root: Path, rows: dict) -> tuple[dict, str, float]:
    """Identify the full-data endpoint selected by the sealed pruning experiment."""
    plan, lock, decision = (
        sealed_read(root / f)
        for f in ("plan.json", "choices.json", "decisions/full.json")
    )
    v = decision["value"]
    if (
        plan["training"] != content_sha256(rows)
        or lock["plan"] != plan["artifact_sha256"]
        or decision["inputs"]["plan"] != plan["artifact_sha256"]
        or lock["folds"]["full"] != decision["artifact_sha256"]
        or plan["official_validation_accessed"]
        or plan["test_accessed"]
        or v["fold"] != "full"
        or v["status"] != "qualified"
        or v["selected"] not in v["accepted_sizes"]
        or len(v["endpoint"]["centers"]) != v["selected"]
    ):
        raise ValueError("Pruned endpoint differs from its sealed selection")
    return v["endpoint"], decision["artifact_sha256"], v["fit_cap"]


def export_qualified(result: dict, model: dict, out: Path) -> None:
    """Export the changed endpoint only if it retains training curve protections."""
    if not result["qualification"]["passed"]:
        return
    revised = change_gain(model, result["gain_fit"]["gain"])
    sealed_write(
        out / "calibrated-model.json",
        {
            "endpoint": revised,
            "family": "pruned_meal_response",
            "evidence": result["artifact_sha256"],
            "source": result["identity"]["model"],
            "shape_checks": result["qualification"],
            "fit_ids": revised["fit_ids"],
        },
    )


def run(
    out: Path = DEFAULT,
    archive: Path = guard_trial.DEFAULT,
    pruned_source: Path | None = None,
) -> dict:
    """Evaluate the frozen model and a descriptive within-training parameter change."""
    rows = ode.load_rows()
    if pruned_source is None:
        model_file = sealed_read(archive / "model.json")
        if model_file["family"] != "guarded96":
            raise ValueError("Expected frozen 96-center whole-curve model")
        model, digest, cap = model_file["endpoint"], model_file["artifact_sha256"], None
    else:
        model, digest, cap = read_pruned(pruned_source, rows)
    support = matched_support(rows)
    if set(rows) != set(model["fit_ids"]):
        raise ValueError("Training events differ from frozen model")
    original = float(model["reference"]["parent"]["parameters"]["i_infusion"])
    _, low, high = ode.PARAMETERS["i_infusion"]
    identity = {
        "protocol": "t2-matched-infusion-contrast-1",
        "training": content_sha256(rows),
        "model": digest,
        "bounds": [low, high],
        "fit_target": "post-onset insulin difference in matched training events",
        "model_selection": False,
        "official_validation_accessed": False,
        "test_accessed": False,
    }
    if cap is not None:
        identity.update(
            {"pruned_training_error_cap": cap, "centers": len(model["centers"])}
        )
    dest = out / "infusion-contrast.json"
    if dest.exists():
        old = sealed_read(dest)
        if old["identity"] != identity:
            raise ValueError("Frozen contrast inputs changed")
        if cap is not None:
            export_qualified(old, model, out)
        return old
    prior = {i: guard.predict(model, r) for i, r in rows.items()}
    r, a = rows[INFUSED], rows[REFERENCE]
    measured = np.subtract(r["targets"]["I"], a["targets"]["I"])
    start = support["first_interval"]
    imax = start + int(np.argmax(measured[start:]))

    def diff(g: float) -> np.ndarray:
        return guard.predict(change_gain(model, g), r)["I"] - prior[REFERENCE]["I"]

    def mse(g: float) -> float:
        return float(np.mean((diff(g)[start:] - measured[start:]) ** 2))

    opt = minimize_scalar(
        mse, method="bounded", bounds=(low, high), options={"xatol": 1e-11}
    )
    if not opt.success:
        raise ValueError("Infusion gain profile did not converge")
    gain = min([original, low, high, float(opt.x)], key=mse)
    modified = {i: guard.predict(change_gain(model, gain), r) for i, r in rows.items()}
    other_max = max(
        float(np.max(abs(curve - prior[i][k])))
        for i, d in modified.items()
        if i != INFUSED
        for k, curve in d.items()
    )
    if other_max > 1e-10:
        raise ValueError("Changing infusion gain affected an uninfused event")
    v = {n: s**2 for n, s in model["reference"]["parent"]["scales"].items()}
    record = {}
    for key, g, predictions in (("old", original, prior), ("gain_fit", gain, modified)):
        delta = np.subtract(predictions[INFUSED]["I"], predictions[REFERENCE]["I"])
        record[key] = {
            **summarize(rows, predictions, v),
            "gain": g,
            "at_max_contrast": float(delta[imax]),
            "contrast_rmse": float(
                np.sqrt(np.mean((delta[start:] - measured[start:]) ** 2))
            ),
            "contrast": delta.tolist(),
        }
    extra = {}
    if cap is not None:
        min_values = {
            n: min(float(p[n].min()) for p in modified.values()) for n in ode.TARGETS
        }
        max_error = max(
            float(np.max(np.abs(modified[i]["I"] - r["targets"]["I"])))
            for i, r in rows.items()
        )
        full_meals = sorted(i for i, r in rows.items() if np.any(r["inputs"][ode.MEAL]))
        q = {
            "max_insulin_error": max_error,
            "fit_cap": cap,
            "min_targets": min_values,
            "all_meal_ids": full_meals,
            "strict_meals": record["gain_fit"]["strict_meals"],
            "passed": (
                sorted(record["gain_fit"]["strict_meals"]) == full_meals
                and max_error <= cap + guard.ERROR_TOL
                and min(min_values.values()) >= 0
                and other_max == 0
            ),
        }
        extra["qualification"] = q
    result = sealed_write(
        dest,
        {
            "identity": identity,
            "support": support,
            "series_time": r["time"],
            "observed_max": float(measured[imax]),
            "at_minute": float(r["time"][imax]),
            "measured": measured.tolist(),
            "uninfused_max_change": other_max,
            "scalar_fit_evaluations": int(opt.nfev) + 4,
            **record,
            **extra,
        },
    )

    if cap is not None:
        export_qualified(result, model, out)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pruned-source", type=Path)
    parser.add_argument("--source", type=Path, default=guard_trial.DEFAULT)
    args = parser.parse_args()
    dest = args.output or (
        args.pruned_source / "gain-fit" if args.pruned_source else DEFAULT
    )
    result = run(dest, args.source, args.pruned_source)
    print(result["old"]["at_max_contrast"], result["gain_fit"]["at_max_contrast"])
