"""Bounded T2 rehearsal of an inherited reduced ODE on public events."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.research import revision_allocation as allocation
from scripts import run_t2_meal_history_revision as splits
from scripts import run_t2_witness_revision as study
from scripts import t2_insulin_undershoot_fits as fasting
from scripts import t2_meal_peak_revision as routed
from scripts import t2_meal_revision_fits as ode
from scripts import t2_witness_revision as revision

PUBLIC = (
    Path(__file__).resolve().parents[1]
    / "artifacts/phase-c-development-final-v2/public"
    / "phase_c_dalla_man_t2_canonical_named_easy_rates_v1"
)
BUDGET = 1200
WIDTH = 2
CONTROL = "linear"
HYPOTHESES = {
    CONTROL: "Additive filtered meal and delayed excess-glucose stimulation",
    "saturate:glucose": "Excess-glucose stimulation saturates before its delay",
    "saturate:meal": "Filtered meal stimulation saturates",
    "gate:meal:glucose": "Excess glucose modifies the filtered meal drive",
    "gate:glucose:meal": "Filtered meal modifies glucose stimulation before its delay",
}


def _rows(split: str) -> dict:
    """Translate a sealed public split to the native fitter's field names."""
    if split not in {"train", "val"}:
        raise ValueError("Require a public training or validation split")
    packet = read_seal(PUBLIC / f"{split}.json")
    rows = {}
    for item in packet["rows"]:
        event = item["trajectory_id"]
        if not event.startswith(split + "_") or event in rows:
            raise ValueError("Invalid event IDs for requested split")
        rows[event] = {
            k: item[k] for k in ("trajectory_id", "time", "auxiliaries", "targets")
        } | {"inputs": item["external_inputs"], "covariates": item["fixed_covariates"]}
    expected = 16 if split == "train" else 4
    if len(rows) != expected:
        raise ValueError(
            "Unexpected number of registered T2 training/validation events"
        )
    return rows


def plan() -> dict:
    """Freeze the folds, operators, and budgets on public training events."""
    rows = _rows("train")
    folds = splits.panels(set(rows))
    discover = folds["fold0"]["fit_ids"]
    return {
        "public_hashes": {
            name: sha256((PUBLIC / name).read_bytes()).hexdigest()
            for name in ("proposer_prompt.txt", "specification.json", "train.json")
        },
        "public_task": (PUBLIC / "proposer_prompt.txt")
        .read_text()
        .split("B. Available data")[0],
        "fit_budget": BUDGET,
        "width": WIDTH,
        "control": CONTROL,
        "target": "I",
        "discovery": discover,
        "folds": {
            f: {
                "assess": d["assessment_ids"],
                "fit": sorted(set(rows) - set(d["assessment_ids"])),
            }
            for f, d in folds.items()
        },
        "selection_ids": sorted(set(rows) - set(discover)),
        "all_train_ids": sorted(rows),
        "possible_hypotheses": HYPOTHESES,
        "allocation": (
            "Profile on eight predeclared discovery events. Apply explore, width "
            "two. Score the selected families and additive control on the other "
            "eight events with fold-specific coefficients. Report remaining OOF "
            "scores separately."
        ),
        "deployment": (
            "Fit the common parent on all 16 training events and continue the "
            "insulin coefficients for each retained arm, starting each edit at "
            "zero strength."
        ),
        "manual_steps": [
            (
                "The five-state routed parent, training-set calibration, choice of "
                "insulin as revision target, meal and glucose source labels, peak "
                "thresholds, reference families, and historical grouping were "
                "inherited from prior T2 investigations."
            ),
            (
                "The two possible sources and four candidate edits are fixed. "
                "Variables, graph and feature definitions are supplied by the "
                "adapter."
            ),
            (
                "The same official validation events were scored in prior T2 "
                "investigations. This rehearsal evaluates its frozen decision rule "
                "on a reused development set."
            ),
        ],
        "provenance": (
            "Phase C public T2-easy prompt and sealed public train trajectories. "
            "New fits start from registered coefficient defaults."
        ),
    }


def _parent(rows: list[dict]) -> dict:
    """Calibrate fasting levels and fit the five-state ODE from its default start."""
    ids = [r["trajectory_id"] for r in rows]
    ins, gp = fasting.fasting_references(rows)
    stats = ode._normalizers(rows)
    ref = {
        "fit_ids": ids,
        "substeps": 2,
        "basal_level": ins["basal_level"],
        "fasting_glucose": gp["fasting_glucose"],
        "normalizers": stats,
        "scales": {k: stats[k][1] for k in ode.TARGETS},
    }
    # The native solver accepts an equation and starting parameters with the
    # fitting cohort.
    # No optimizer has run at this point.
    start = {
        "reference": ref,
        "family": "secretion",
        "drive": "combined",
        "fit_ids": ids,
        "nfev": 0,
        "objective": None,
        "parameters": {
            k: float(v[0]) for k, v in routed.base.parameter_spec("secretion").items()
        },
    }
    return routed.fit(start, rows, "routed", budget=BUDGET) | {
        "fit_source": "simulated"
    }


def forecast(model: dict, inputs: dict) -> dict:
    """Generate all targets with supplied forcing paths and observed Gp(0), I(0)."""
    if set(inputs["targets"]) != {"Gp", "I"} or any(
        len(x) != 1 for x in inputs["targets"].values()
    ):
        raise ValueError("Forecast requires only Gp(0) and I(0) as target inputs")
    values = revision.predict(model, inputs)
    if any(
        len(v) != len(inputs["time"]) or not np.isfinite(v).all() or min(v) < -1e-10
        for v in values.values()
    ):
        raise ValueError("Nonfinite, negative or incomplete T2 trajectory")
    return {k: v.tolist() for k, v in values.items()}


def validation_inputs() -> dict:
    return {k: splits.seq.forecast_inputs(v) for k, v in _rows("val").items()}


def validation_observations() -> dict:
    return _rows("val")


def score(model: dict, full_row: dict, predicted: dict) -> dict:
    """Score with fitting variances and the inherited meal criteria."""
    variance = {k: model["reference"]["scales"][k] ** 2 for k in ode.TARGETS}
    pred = {k: np.asarray(v) for k, v in predicted.items()}
    m = study.prior.old.prior.scores.measure(full_row, pred, variance)
    observed, d = study.prior.recovery_details(m, full_row, pred["I"], "simulated")
    criteria = (
        "peak_pass",
        "height_pass",
        "joint_timing",
        "first_profile",
        "recovery_pass",
    )
    features = {k: None if d[k] is None else bool(d[k]) for k in criteria}
    features["fasting"] = (
        None
        if m["fasting"] is None
        else m["fasting"]["last_hour_insulin_rmse"] <= study.prior.ABSOLUTE_INSULIN
    )
    if m["meal_count"] >= 2 and len(observed["peak_heights"]) == 2:
        heights = observed["peak_heights"]
        predicted_heights = d["peak_heights"]
        contrast = float(heights[1] - heights[0])
        pred_contrast = (
            float(predicted_heights[1] - predicted_heights[0])
            if len(predicted_heights) == 2
            else None
        )
        peak_order = {
            "observed_second_minus_first": contrast,
            "forecast_second_minus_first": pred_contrast,
            "same_order": pred_contrast is not None
            and bool(np.sign(contrast) == np.sign(pred_contrast)),
        }
    else:
        peak_order = None
    return {
        "peak_recovery_pass": d["peak_recovery_pass"],
        "split_meal_peak_order": peak_order,
        "observed_peak_heights": observed["peak_heights"],
        "forecast_peak_heights": d["peak_heights"],
        "peak_height_tolerance": d["height_tolerance"],
        "late_change_error": d["late_change_error"],
        "nmse": m["nmse"],
        "target_nmse": m["target_nmse"],
        "features": features,
        "observed_peaks": observed["peaks"],
        "forecast_peaks": d["peaks"],
        "observed_lag": observed["lag_min"],
        "forecast_lag": d["lag_min"],
        "terminal_insulin_error": d["end_level_error"],
        "meal_count": m["meal_count"],
    }


def _start(parent: dict, arm: str) -> dict:
    """Start each continuation at the common parent (all edits are nested at zero)."""
    if arm == CONTROL:
        return dict(revision.LINEAR)
    kind, source, *modifier = arm.split(":")
    return {
        "id": arm,
        "kind": kind,
        "source": source,
        "modifier": next(iter(modifier), None),
        "start_strength": 0.0,
        "start_gain": parent["parameters"][revision.GAINS[source]],
    }


def _equation(arm: str) -> str:
    clauses = routed.equations("secretion", "routed")
    form = {
        "linear": "M*=M, Q*=Q",
        "saturate:meal": "M*=M/(1+bM), Q*=Q",
        "saturate:glucose": "M*=M, Q*=Q/(1+bQ)",
        "gate:meal:glucose": "M*=M(1+b Q/(1+Q)), Q*=Q",
        "gate:glucose:meal": "M*=M, Q*=Q(1+b M/(1+M))",
    }[arm]
    return " | ".join(
        [
            clauses["meal"],
            clauses["glucose"],
            "Q=[(Gp-max(Gp(0),Gfast))/sdG]_+",
            form,
            "tau_delay S'=i_glucose Q*-S, S(0)=0",
            "J=i_meal M*",
            "B is the calibrated fasting level",
            "H=muI+sdI*(i_offset+i_egp E+i_infusion v+i_glucose z(0)+J+S)",
            "tau_insulin I'=max(B exp(-[(Gfast-Gp)/sdG]_+)+sdI*(J+S),H)-I",
            clauses["action"],
            clauses["disposal"],
        ]
    )


def train(root: Path, plan: dict) -> dict:
    """Fit and score candidate families on split and pooled training events."""
    rows = _rows("train")
    digest = content_sha256(plan)

    def cached(key, make, **inputs):
        return splits.cached(root / f"{key}.json", {"plan": digest, **inputs}, make)[
            "value"
        ]

    def fit_parent(key, ids):
        return cached(f"{key}/parent", lambda: _parent([rows[i] for i in ids]), ids=ids)

    ids = plan["discovery"]
    parent = fit_parent("discovery", ids)
    proposal = cached(
        "discovery/profile",
        lambda: revision.propose(parent, [rows[i] for i in ids]),
        parent=content_sha256(parent),
    )
    assignment = allocation.allocate(proposal, width=WIDTH, policy="explore")
    arms = [CONTROL, *assignment["selected"]]

    failures = {arm: [] for arm in arms}
    parent_calls = {"discovery": parent["nfev"]}

    def fit_arms(key, ids):
        base = fit_parent(key, ids)
        data = [rows[i] for i in ids]
        parent_calls[key] = base["nfev"]

        def attempt(arm):
            try:
                return revision.fit(base, data, _start(base, arm), budget=BUDGET)
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                return {"failure": str(exc)}

        endpoints = {}
        for a in arms:
            receipt = cached(
                f"{key}/{a}",
                lambda a=a: attempt(a),
                arm=a,
                parent=content_sha256(base),
            )
            if "failure" in receipt:
                failures[a].append({"stage": key, "reason": receipt["failure"]})
            else:
                endpoints[a] = receipt
        return endpoints

    events = {k: {} for k in arms}
    errors = {k: {} for k in ode.TARGETS}
    costs = {}
    for f, panel in plan["folds"].items():
        fits = fit_arms(f, panel["fit"])
        costs[f] = {k: ep["nfev"] for k, ep in fits.items()}
        for i in panel["assess"]:
            x = splits.seq.forecast_inputs(rows[i])
            for k, ep in fits.items():
                try:
                    s = score(ep, rows[i], forecast(ep, x))
                except (ArithmeticError, ValueError) as exc:
                    failures[k].append({"stage": f, "event": i, "reason": str(exc)})
                    continue
                events[k][i] = s
                if k == CONTROL:
                    for target in ode.TARGETS:
                        errors[target][i] = s["target_nmse"][target]
    models = fit_arms("deployment", plan["all_train_ids"])
    costs["deployment"] = {k: ep["nfev"] for k, ep in models.items()}
    refinement = {}
    for k, ep in models.items():
        values = {}
        for i, row in rows.items():
            x = splits.seq.forecast_inputs(row)
            try:
                native = forecast(ep, x)
                fine = revision.predict(ep, x, substeps=4 * ep["reference"]["substeps"])
                if any(
                    fine[target].shape != (len(row["time"]),)
                    or not np.isfinite(fine[target]).all()
                    or fine[target].min() < -1e-10
                    for target in ode.TARGETS
                ):
                    raise ValueError("Invalid fourfold-refined forecast")
                values[i] = {
                    target: float(np.max(np.abs(fine[target] - native[target])))
                    for target in ode.TARGETS
                }
            except (ArithmeticError, ValueError) as exc:
                failures[k].append(
                    {"stage": "deployment", "event": i, "reason": str(exc)}
                )
        refinement[k] = values
    n_coefficients = len(routed.base.parameter_spec("secretion"))
    return {
        "control": CONTROL,
        "target": "I",
        "parent_target_errors": errors,
        "parent_fit_calls": parent_calls,
        "hard_failures": failures,
        "deployment_grid_maximum_absolute_difference": refinement,
        "candidates": {
            k: {
                "hypothesis": HYPOTHESES[k],
                "complexity": n_coefficients + int(k != CONTROL),
                "valid": not failures[k],
                "invalid_reason": "; ".join(x["reason"] for x in failures[k]),
                "realization": (
                    CONTROL
                    if k == CONTROL
                    or (
                        k in models
                        and (
                            models[k]["strength"] == 0
                            or models[k]["parameters"][
                                revision.GAINS[models[k]["revision"]["source"]]
                            ]
                            == 0
                        )
                    )
                    else k
                ),
                "events": {
                    i: events[k][i] for i in plan["selection_ids"] if i in events[k]
                },
            }
            for k in arms
        },
        "models": models,
        "equations": {k: _equation(k) for k in models},
        "all_oof_events": events,
        "fit_calls": costs,
        "allocation": assignment,
        "generated": proposal["generated"],
        "profile_calls": proposal["screen_evaluations"],
    }
