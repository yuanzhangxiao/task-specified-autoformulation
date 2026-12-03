"""Public CSTR-easy adapter for the bounded two-benchmark forecast rehearsal."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.revision_allocation import allocate
from autoformalism.staged_topology import content_hash
from scripts import revision_round_reactor as reactor
from scripts import thermal_balance_trial as thermal
from scripts import thermal_forecast_continuation as continuation
from scripts.construction_functions import file_hash

CONTROL = "heat_C1"
PARENT_NMSE_TRIGGER = 0.1


def _key(law, power):
    return f"heat_C{power:g}" + ("_T" if law != "concentration" else "")


def plan() -> dict:
    """Register the public task, inherited family, training split and fit limits."""
    spec = thermal._read(reactor.PUBLIC, thermal.EASY, "specification")
    if thermal.eligibility(spec)["status"] != "applicable":
        raise ValueError("The heat balance needs measured T and supplied Tf, Tj and C")
    ids = sorted(
        r.trajectory_id for r in thermal._read(reactor.PUBLIC, thermal.EASY, "train")
    )
    select = ids[3::4]
    if len(select) < 2:
        raise ValueError("At least two whole selection events are required")
    return {
        "benchmark": thermal.EASY,
        "target": "T",
        "public_task": (reactor.PUBLIC / thermal.EASY / "proposer_prompt.txt")
        .read_text()
        .split("B. Available data")[0],
        "selection_ids": select,
        "protocol": "bounded-cstr-rehearsal-1",
        "prompt_sha256": file_hash(
            reactor.PUBLIC / thermal.EASY / "proposer_prompt.txt"
        ),
        "specification_sha256": thermal.FILES[thermal.EASY, "specification"],
        "train_sha256": thermal.FILES[thermal.EASY, "train"],
        "split": {
            "fit": [i for i in ids if i not in select],
            "selection": select,
            "final_fit": ids,
        },
        "public_roles": {
            "targets": spec["targets"],
            "auxiliaries": spec["auxiliaries"],
            "external_inputs": spec["external_inputs"],
        },
        "control": CONTROL,
        "heat_laws": list(continuation.FAMILIES),
        "concentration_powers": list(reactor.SCREEN_POWERS),
        "width": 2,
        "fit_budget": {
            "width": 2,
            "optimizer_starts": 2,
            "window_partitions": [15, 1],
            "max_nfev_per_stage": 8,
            "per_candidate_nfev_ceiling": 1200,
        },
        "allocation": (
            "explore; supported if fit-only two-fold interval rate RMSE improves "
            "on parent; rank by RMSE"
        ),
        "fitting_trigger": {"any_fitting_event_parent_nmse_above": PARENT_NMSE_TRIGGER},
        "accuracy_metric": (
            "Mean squared temperature error divided by variance of the fitting "
            "temperatures. Grid includes t0."
        ),
        "provenance": (
            "Inherited public CSTR-easy balance and heat-law grammar from the "
            "earlier reactor development study. Earlier public validation "
            "outcomes for this benchmark were seen during method development."
        ),
        "manual_steps": [
            (
                "Hand-encoded feed, jacket and heat components in the publicly "
                "requested temperature balance."
            ),
            (
                "Concentration and inverse-temperature response families, allowed "
                "powers, positive gains and search bounds were supplied in the "
                "existing reactor adapter."
            ),
            (
                "The parent trigger 0.1 NMSE is an experimental tolerance. The "
                "public task supplies no numeric threshold."
            ),
        ],
        "forecast": (
            "Initialize at measured T0. Integrate with supplied Tf, Tj and C. As "
            "in the reference fitter, the nodal reaction covariate C^p and the "
            "temperature forcings are interpolated linearly between samples. "
            "Require positive absolute temperature and 2-vs-4-substep agreement "
            "within 1% of the fitting-temperature SD."
        ),
    }


def _input(row):
    return {
        "time": list(row.time),
        "T0": row.targets["T"][0],
        "Tf": list(row.inputs["Tf"]),
        "Tj": list(row.auxiliaries["Tj"]),
        "C": list(row.auxiliaries["C"]),
    }


def _observed(row):
    return {"time": list(row.time), "targets": {"T": list(row.targets["T"])}}


def validation_inputs() -> dict:
    """Supply just initial T and the public forcing, for post-freeze forecasts."""
    return {
        r.trajectory_id: _input(r)
        for r in thermal._read(reactor.PUBLIC, thermal.EASY, "val")
    }


def validation_observations() -> dict:
    """Return scoring outcomes separately from forecasting inputs."""
    return {
        r.trajectory_id: _observed(r)
        for r in thermal._read(reactor.PUBLIC, thermal.EASY, "val")
    }


def _roll(model, inputs, steps):
    c = np.asarray(inputs["C"])
    if np.any(c < 0) or not np.isfinite(c).all():
        raise ValueError("A nonnegative finite measured concentration is required")
    return thermal.predict(
        inputs["time"],
        inputs["Tf"],
        inputs["Tj"],
        c ** model["power"],
        inputs["T0"],
        model,
        steps,
    )


def forecast(model: dict, inputs: dict) -> dict:
    """Roll forward without a future target; certify integration on two grids."""
    if set(inputs) != {"time", "T0", "Tf", "Tj", "C"}:
        raise ValueError("Only time, measured T0 and supplied forcings are allowed")
    coarse, fine = (_roll(model, inputs, n) for n in (2, 4))
    if np.max(np.abs(fine - coarse)) > 0.01 * model["scale_K"]:
        raise ArithmeticError("Whole-event forecast failed the integration grid check")
    return {"T": fine.tolist()}


def score(model: dict, full_row: dict, predicted: dict) -> dict:
    """Evaluate a sealed prediction using its fitting-only normalization."""
    ref, pred = (
        np.asarray(x, dtype=float) for x in (full_row["targets"]["T"], predicted["T"])
    )
    if (
        ref.ndim != 1
        or ref.size < 2
        or pred.shape != ref.shape
        or not np.isfinite([ref, pred]).all()
    ):
        raise ValueError("Predictions and temperature measurements must align")
    mse = float(np.mean(((ref - pred) / model["scale_K"]) ** 2))
    return {
        "nmse": mse,
        "target_nmse": {"T": mse},
        "features": {
            "positive_temperature": bool(np.min(pred) > 0),
            "three_active_heat_balance_terms": all(
                model["best"][k] > reactor.COEFFICIENT_FLOOR for k in ("a", "b", "c")
            ),
        },
        "rmse_K": float(np.sqrt(np.mean((ref - pred) ** 2))),
        "peak_error_K": float(np.max(pred) - np.max(ref)),
    }


def _screen(rows, design, parent_events):
    curves = {}
    for power in design["concentration_powers"]:
        adjusted = reactor._with_power(rows, power)
        errors = {law: [] for law in design["heat_laws"]}
        for f in (0, 1):
            fits = thermal.fit(adjusted[f::2], design["heat_laws"])
            for law, model in fits.items():
                errors[law].append(thermal.rate_error(adjusted[1 - f :: 2], model))
        for law, pair in errors.items():
            if any(loss is None for loss in pair):
                continue
            sse, duration = np.sum(pair, axis=0)
            rmse = float(np.sqrt(sse / duration))
            if np.isfinite(rmse):
                key = _key(law, power)
                curves[key] = {
                    "id": key,
                    "law": law,
                    "power": power,
                    "source": "C",
                    "modifier": "T" if law != "concentration" else None,
                    "rank": [rmse],
                    "resolved": False,
                }
    parent_score = curves.pop(CONTROL)["rank"]
    supported = sorted(
        (k for k, v in curves.items() if v["rank"] < parent_score),
        key=lambda k: (curves[k]["rank"], k),
    )
    nomination = {
        "generated": list(curves),
        "supported": supported,
        "candidates": curves,
        "triggers": {
            eid: {"passed": nmse <= PARENT_NMSE_TRIGGER}
            for eid, nmse in parent_events.items()
        },
    }
    return {
        "allocation": allocate(
            nomination, width=design["fit_budget"]["width"], policy="explore"
        ),
        "nomination": nomination,
        "control_cv_rate_rmse": parent_score[0],
    }


def _cached(root, key, signature, compute):
    path = root / f"{key}.json"
    if path.exists():
        receipt = sealed_read(path)
        if receipt["inputs"] != signature:
            raise ValueError(f"Checkpoint inputs changed for {key}")
        return receipt["result"]
    result = compute()
    sealed_write(path, {"inputs": signature, "result": result})
    return result


def _fit(rows, law, power, budget):
    """Fit on the supplied training events, select coefficients on those events only."""
    adjusted = reactor._with_power(rows, power)
    scale = float(np.std(np.concatenate([r.targets["T"] for r in rows])))
    template = thermal.fit(adjusted, [law])[law]
    parent = thermal.fit(rows, ["concentration"])["concentration"]
    initial = continuation._vector(template)
    shared = continuation._vector(parent) + ([0.125] if len(initial) == 4 else [])
    batches = {
        n: continuation.windows(adjusted, n) for n in budget["window_partitions"]
    }
    vectors, stages = [initial, shared], []
    for start in (initial, shared):
        v = start
        for n, batch in batches.items():
            try:
                res = continuation.optimize(
                    batch,
                    v,
                    template["T_min"],
                    template["T_max"],
                    scale,
                    limit=budget["max_nfev_per_stage"],
                )
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                stages.append({"partitions": n, "failure": str(exc)})
                break
            stages.append({"partitions": n, "nfev": res["nfev"]})
            v = res["vector"]
            vectors.append(v)
    ranked = []
    for v in dict.fromkeys(tuple(v) for v in vectors):
        if not all(np.isfinite(v)) or min(v[:3]) <= reactor.COEFFICIENT_FLOOR:
            continue
        try:
            residual, _, clipped = continuation.residual_jacobian(
                batches[1], np.asarray(v), template["T_min"], template["T_max"], scale
            )
            if not clipped and np.isfinite(residual).all():
                ranked.append((float(np.mean(residual**2)), v))
        except (ArithmeticError, ValueError):
            continue
    for _, v in sorted(ranked):
        m = {k: template[k] for k in ("law", "T_min", "T_max")}
        m.update(
            {
                "power": power,
                "scale_K": scale,
                "best": continuation._model(template, v)["best"],
            }
        )
        try:
            events = {
                r.trajectory_id: score(m, _observed(r), forecast(m, _input(r)))["nmse"]
                for r in rows
            }
        except (ValueError, ArithmeticError):
            continue
        return {"valid": True, "model": m, "events": events, "optimizer_stages": stages}
    return {"valid": False, "model": None, "events": {}, "optimizer_stages": stages}


def train(root: Path, plan: dict) -> dict:
    """Nominate, fit, score on unseen training events and refit before validation."""
    root.mkdir(parents=True, exist_ok=True)
    ids = plan["split"]
    table = {
        r.trajectory_id: r for r in thermal._read(reactor.PUBLIC, thermal.EASY, "train")
    }
    if (
        set(ids["fit"]) & set(ids["selection"])
        or set(ids["fit"] + ids["selection"]) != set(table)
        or set(ids["final_fit"]) != set(table)
    ):
        raise ValueError("Fitting and selection events must partition public training")
    design_hash = content_hash(plan)
    fit_rows = [table[k] for k in ids["fit"]]

    def fitted(key, law, power, stage):
        rows = [table[e] for e in ids[stage]]
        return _cached(
            root,
            f"{stage}-{key}",
            design_hash,
            lambda: _fit(rows, law, power, plan["fit_budget"]),
        )

    control = fitted(CONTROL, "concentration", 1.0, "fit")
    if not control["valid"]:
        raise ValueError("Control requires a qualified fit")
    screen = _cached(
        root,
        "nomination",
        design_hash,
        lambda: _screen(fit_rows, plan, control["events"]),
    )
    candidates, models, equations, audit, previews = {}, {}, {}, {}, {}
    for key in [CONTROL] + screen["allocation"]["selected"]:
        edit = screen["nomination"]["candidates"].get(
            key, {"law": "concentration", "power": 1.0}
        )
        law, power = edit["law"], edit["power"]
        interaction = law != "concentration"
        result = fitted(key, law, power, "fit")
        full = fitted(key, law, power, "final_fit")
        model = result["model"]
        events, predictions = {}, {}
        if model is not None:
            for eid in ids["selection"]:
                r = table[eid]
                try:
                    prediction = forecast(model, _input(r))
                    events[eid] = score(model, _observed(r), prediction)
                    predictions[eid] = prediction
                except (ValueError, ArithmeticError) as exc:
                    events[eid] = {
                        "nmse": None,
                        "features": {"positive_temperature": False},
                        "failure": str(exc),
                    }
        valid = (
            result["valid"]
            and full["valid"]
            and all(e["nmse"] is not None for e in events.values())
        )
        hypothesis = f"Reaction heat scales with concentration to power {power:g}" + (
            " and increases with reactor temperature" if interaction else " alone"
        )
        candidates[key] = {
            "hypothesis": hypothesis,
            "complexity": 3 + int(interaction) + int(power != 1),
            "valid": valid,
            "events": events,
        }
        if full["valid"]:
            models[key] = full["model"]
        equations[key] = (
            f"dT/dt = a(Tf - T) + b(Tj - T) + c C^{power:g}"
            + (" exp[β (1/Tmin - 1/T)/(1/Tmin - 1/Tmax)]" if interaction else "")
            + ", T(0) = observed T(0)"
        )
        audit[key] = {
            "internal_fit_stages": result["optimizer_stages"],
            "all_training_fit_stages": full["optimizer_stages"],
        }
        previews[key] = predictions
    return {
        "control": CONTROL,
        "target": "T",
        "candidates": candidates,
        "models": models,
        "equations": equations,
        "nomination": screen,
        "optimizer": audit,
        "selection_forecasts": previews,
        "parent_target_errors": {
            "T": {
                eid: row["nmse"] for eid, row in candidates[CONTROL]["events"].items()
            }
        },
    }
