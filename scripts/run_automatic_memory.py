"""Revise a scalar forecast from a public task and training events."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import fmean

import numpy as np
import scipy

from autoformalism.benchmarks.audited_release import read_seal
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import automatic_memory_repair as nomination
from autoformalism.research import constant_input_turns as turns
from autoformalism.research import local_scalar_extension as extension
from autoformalism.research import memory_forecast_selection as selection_policy
from autoformalism.research import scalar_repair_obligations as obligations
from scripts import memory_scalar_parents as parents

fixed = parents.fixed
RADIUS = 4
MEMORY_COST = 4
EVALUATIONS = 30


def contract(spec: dict, prompt: str) -> tuple[dict, str | None]:
    """Admit the published scalar, shared-preparation, exogenous-input protocol."""
    if prompt.strip() != spec["public_prompt"].strip():
        raise ValueError("Public specification and prompt disagree")
    targets, drivers = spec["targets"], spec["external_inputs"]
    if (
        len(targets) != 1
        or not 1 <= len(drivers) <= 3
        or spec["auxiliaries"]
        or spec["fixed_covariates"]
        or len(set(targets + drivers)) != 1 + len(drivers)
    ):
        return {}, "requires_one_target_and_one_to_three_exogenous_inputs"
    if (
        spec.get("input_contract") != "continuous-rates-1"
        or "all external inputs are continuous piecewise-linear" not in prompt.lower()
    ):
        return {}, "input_interpolation_unverified"
    prep = " ".join((spec.get("preparation_contract") or "").lower().split())
    # Recognize the released affirmative clauses. An unfamiliar interpretation
    # of hidden initialization needs a separate protocol.
    clauses = re.split(r"[.;] ?", prep.rstrip("."))
    resets = {
        "before every run, unobserved initial quantities are reset to the same "
        "reproducible preparation",
        "before every run, the device is returned to the same reproducible "
        "internal preparation",
    }
    sharing = {
        "use globally shared initialization parameters",
        "use that reading, any supplied initial auxiliary readings, and globally "
        "shared initialization parameters",
        "unobserved initial quantities are shared across runs",
    }
    compatible = {
        "the initial target reading may vary",
        "do not fit validation-specific hidden initials",
        "their values and the internal dimension are not supplied",
        "the measured initial output may vary and must initialize the output",
        "there is no unrecorded prehistory or trajectory-specific hidden preparation",
    }
    if (
        not set(clauses) & resets
        or not set(clauses) & sharing
        or set(clauses) - resets - sharing - compatible
    ):
        return {}, "common_preparation_unverified"
    if any(
        type(spec.get(k)) not in (int, float) or spec[k] != 0
        for k in ("noise_sd_fraction", "initial_observation_noise")
    ):
        return {}, "exact_observation_contract_unverified"
    annotations = re.findall(
        r"^- ([A-Za-z_]\w*)\(t\):[^\n]*?\[unit: ([^\]]+)\]", prompt, re.M
    )
    supplied_units = dict(annotations)
    if len(supplied_units) != len(annotations):
        return {}, "ambiguous_unit_annotations"
    return {n: supplied_units.get(n, "") for n in targets + drivers}, None


def forecast(model: dict, row: dict, target: str) -> np.ndarray:
    """One rollout uses the target initial value and the supplied schedules."""
    kwargs = fixed.pilot.inputs(row, target)
    if model.get("kind") in ("lag", "scalar") and "input_centers" in model:
        return extension.forecast(model, **kwargs)
    return fixed.scalar.forecast(model, **kwargs)


def assess(model: dict, rows: list[dict], target: str, scale: float) -> dict:
    """Compute identical shape and equal-event errors for every fitted endpoint."""
    events = {}
    for row in rows:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                scores = fixed.shapes.measure_shape(
                    row["time"],
                    row["targets"][target],
                    forecast(model, row, target),
                    scale,
                )
            if not np.isfinite(scores["nmse"]):
                raise ValueError("Nonfinite forecast loss")
            events[row["id"]] = {"nmse": scores["nmse"], "features": scores["features"]}
        except fixed.FIT_ERRORS as exc:
            events[row["id"]] = {"error": f"{type(exc).__name__}: {exc}"}
    if any("error" in e for e in events.values()):
        return {"events": events, "status": "forecast_failure"}
    return {"events": events, "mean_nmse": fmean(e["nmse"] for e in events.values())}


def held_forecast(model: dict, fitting: list[dict], target: str, trigger: dict) -> list:
    """Measure both signed changes and absolute error on each material fitting hold."""
    results = []
    observed = {row["id"]: row for row in fitting}
    for w in trigger["witnesses"]:
        if not w["material"]:
            continue
        event = observed[w["event"]]
        a, b = w["rise"]["indices"]
        c, d = w["fall"]["indices"]
        i, j = w["interval_indices"]
        y = np.asarray(event["targets"][target])
        record = {
            "event": w["event"],
            "interval_indices": [i, j],
            "observed_rise": float(y[b] - y[a]),
            "observed_fall": float(y[d] - y[c]),
            "bound": w["max_error_lower_bound"],
        }
        try:
            pred = forecast(model, event, target)
            up, down = float(pred[b] - pred[a]), float(pred[d] - pred[c])
            err = float(np.max(np.abs(pred[i : j + 1] - y[i : j + 1])))
            if not np.isfinite([up, down, err]).all():
                raise ValueError("Nonfinite hold forecast")
            # Roundoff on a flat prediction cannot establish either direction.
            eps = (
                64
                * np.finfo(float).eps
                * max(1.0, float(np.max(np.abs(pred[i : j + 1]))))
            )
            record.update(
                predicted_rise=up,
                predicted_fall=down,
                worst_abs_error=err,
                reproduces_both=bool(up > eps and down < -eps),
            )
        except fixed.FIT_ERRORS as exc:
            record.update(error=str(exc), reproduces_both=False)
        results.append(record)
    return results


def fallback(upstream: dict, reason: str) -> dict:
    """Export unchanged upstream minima or the original diagnostic control."""
    original = upstream["original_id"]
    minima = upstream["decision"]["adequate"]
    starts, actions = {}, {}
    for key in sorted({original, *minima}):
        roles = (["original_control"] if key == original else []) + (
            ["minimum"] if key in minima else []
        )
        cost = upstream["entries"][key]["cost"]
        starts[key] = {
            "roles": roles,
            "model": upstream["models"][key],
            "parent_cost": cost,
            "carrier": upstream["entries"][key]["carrier"],
            "endpoint_ids": [key],
        }
        actions[key] = {
            "kind": "retain",
            "start": key,
            "cost": cost,
            "added_cost": 0,
            "drivers": [],
            "carrier": starts[key]["carrier"],
        }
    return {
        "reason": reason,
        "starts": starts,
        "actions": actions,
        "eligible_parents": minima,
    }


def input_hashes(public: Path) -> dict:
    """Bind public training inputs and numerical decision code before any fit."""
    modules = (
        turns,
        selection_policy,
        nomination,
        extension,
        parents,
        parents.primary,
        fixed,
        fixed.scalar,
        fixed.pilot,
        fixed.shapes,
        fixed.screening,
        fixed.latent,
        fixed.nonlinear,
        fixed.ordered_driver_certificate,
        obligations,
        parents.primary.hybrid,
        parents.primary.edits,
        parents.primary.search,
        fixed.selector,
    )
    files = [Path(__file__), *(Path(m.__file__) for m in modules)]
    files += [
        public / n for n in ("train.json", "specification.json", "proposer_prompt.txt")
    ]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def experiment(root: Path, public: Path) -> dict:
    """Seal the policy, construct scalar parents cold, select, then confirm once."""
    spec = read_seal(public / "specification.json")
    prompt = (public / "proposer_prompt.txt").read_text()
    units, unsupported = contract(spec, prompt)
    plan = sealed_write(
        root / "plan.json",
        {
            "protocol": "automatic-memory-training-1",
            "inputs_and_code": input_hashes(public),
            "versions": [
                fixed.platform.python_version(),
                np.__version__,
                scipy.__version__,
            ],
            "partition": "sorted 16 training IDs; F[::2], S[1::4], C[3::4]",
            "scalar_edit_radius": RADIUS,
            "parent_budget": fixed.pilot.BUDGET,
            "shape_policy": fixed.shapes.SHAPE_POLICY,
            "nmse_limit": fixed.NMSE_LIMIT,
            "trigger": "F hold: reversal bound exceeds half the shape floor",
            "family": "add z to rate; z'=g*(u-mean_F(u))-decay*z, decay>0, shared z0",
            "memory_cost": MEMORY_COST,
            "per_fit_nfev": EVALUATIONS,
            "candidates": "retain, refit, each input lag at minima and original",
            "promotion": "recover all turns and strict/protected F/S; else retain",
            "scientific_qualification": "physical mechanism attribution unresolved",
        },
    )
    sig = plan["artifact_sha256"]
    info = {
        "protocol": plan["protocol"],
        "plan": sig,
        "task": spec.get("benchmark_id", public.name),
        "public_mechanisms": obligations.mechanism_status(
            obligations.public_obligations(prompt)
        ),
    }
    if unsupported:
        return sealed_write(
            root / "summary.json",
            info | {"status": "unsupported", "reason": unsupported},
        )
    target = spec["targets"][0]
    info.update(target=target, unit=units[target])
    rows = fixed.pilot.load_rows(public, "train")
    ids = sorted(rows)
    names = sorted(spec["external_inputs"])
    if len(ids) != 16:
        return sealed_write(
            root / "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_sixteen_training_events"},
        )
    fit_ids, s_ids, c_ids = ids[::2], ids[1::4], ids[3::4]
    fitting, selection = [rows[i] for i in fit_ids], [rows[i] for i in s_ids]
    if any(
        set(r["supplied"]) != set(names) or set(r["targets"]) != {target}
        for r in fitting + selection
    ):
        raise ValueError("Training channels disagree with public specification")
    scale = float(np.std(np.concatenate([r["targets"][target] for r in fitting])))
    if not np.isfinite(scale) or scale <= 0:
        return sealed_write(
            root / "summary.json",
            info
            | {"status": "unsupported", "reason": "requires_positive_fitting_variance"},
        )
    trigger = turns.constant_input_turns(
        fitting,
        target,
        supplied_names=names,
        interpolation="continuous_piecewise_linear",
        exact_observations=True,
        min_uniform_error=0.5
        * scale
        * fixed.shapes.SHAPE_POLICY["absolute_floor_training_sd"],
    )
    sealed_write(root / "trigger.json", {"plan": sig, "trigger": trigger})
    upstream = parents.select_parents(
        root, sig, fitting, selection, target, units, radius=RADIUS, use_prefit=True
    )
    roster = nomination.nominate_memory_repairs(
        original_id=upstream["original_id"],
        decision=upstream["decision"],
        entries=upstream["entries"],
        models=upstream["models"],
        drivers=names,
        triggered=trigger["trigger"],
        memory_cost=MEMORY_COST,
    )
    if roster["status"] == "abstained":
        roster = fallback(upstream, roster["reason"])
    sealed_write(root / "roster.json", {"plan": sig, "roster": roster})
    starts = roster["starts"]
    candidates = {}
    for key, action in roster["actions"].items():
        start = starts[action["start"]]["model"]

        def fit_one(action=action, start=start):
            try:
                model = (
                    start
                    if action["kind"] == "retain"
                    else extension.fit(
                        start,
                        fitting,
                        kind=action["kind"],
                        drivers=tuple(action["drivers"]),
                        max_nfev=EVALUATIONS,
                    )
                )
                return {"model": model}
            except fixed.FIT_ERRORS as exc:
                return {"error": f"{type(exc).__name__}: {exc}"}

        fitted = fixed.pilot.checkpoint(
            root / "fits", fixed.content_hash(key), sig, fit_one
        )
        row = action | fitted | {"driver": next(iter(action["drivers"]), None)}
        if "model" in fitted:
            for label, panel in (("fitting", fitting), ("selection", selection)):
                row[label] = assess(fitted["model"], panel, target, scale)
            row["holds"] = held_forecast(fitted["model"], fitting, target, trigger)
            row["turns_reproduced"] = all(h["reproduces_both"] for h in row["holds"])
        else:
            for label, panel in (("fitting", fitting), ("selection", selection)):
                row[label] = {"events": {r["id"]: dict(fitted) for r in panel}}
            row.update(holds=[], turns_reproduced=False)
        candidates[key] = row
    minima = sorted(k for k, s in starts.items() if "minimum" in s["roles"])
    choice = selection_policy.select_forecasts(candidates, minima)
    # Exploratory plot representative, also fixed before accessing C.
    lag_rows = [
        k
        for k, r in candidates.items()
        if r["kind"] == "lag"
        and r["start"] in minima
        and all("mean_nmse" in r[p] for p in ("fitting", "selection"))
    ]
    choice["diagnostic_lag"] = min(
        lag_rows,
        key=lambda k: (
            sum(candidates[k][p]["mean_nmse"] for p in ("fitting", "selection")),
            k,
        ),
        default=None,
    )
    selected = sealed_write(
        root / "choice.json", {"plan": sig, "choice": choice, "candidates": candidates}
    )
    confirmation = [rows[k] for k in c_ids]
    evaluated = {
        k: r
        | {
            "confirmation": assess(r["model"], confirmation, target, scale)
            if "model" in r
            else {"status": "fit_failed"}
        }
        for k, r in candidates.items()
    }
    return sealed_write(
        root / "summary.json",
        info
        | {
            "status": "complete",
            "trigger": trigger,
            "nomination_reason": roster["reason"],
            "starts": starts,
            "parents": {
                "original_id": upstream["original_id"],
                "decision": upstream["decision"],
                "work": upstream["work"],
            },
            "actions": evaluated,
            "choice": choice,
            "choice_seal": selected["artifact_sha256"],
            "events": {"fitting": fit_ids, "selection": s_ids, "confirmation": c_ids},
            "scale": scale,
        },
    )


def make_report(root: Path, public: Path, result: dict) -> None:
    """Render the frozen choice on fitting and confirmation events."""
    from scripts.report_automatic_memory import render

    panels = []
    if result["status"] == "complete":
        rows = fixed.pilot.load_rows(public, "train")
        actions = result["actions"]
        chosen = result["choice"]["selected"]
        diag = result["choice"]["diagnostic_lag"]
        start = actions[chosen or diag]["start"] if chosen or diag else None
        ref = next(
            (
                k
                for k, r in actions.items()
                if r["start"] == start and r["kind"] == "retain"
            ),
            None,
        )
        plots = {}
        for label, key in (
            ("Parent", ref),
            ("Selected", chosen),
            ("Diagnostic memory", diag),
        ):
            if key and key not in plots.values():
                plots[label] = key
        ids = result["events"]["confirmation"]
        holds = result["trigger"]["witnesses"]
        for i in ([holds[0]["event"]] if holds and holds[0]["material"] else []) + ids:
            row = rows[i]
            if plots:
                panels.append(
                    {
                        "id": i,
                        "time": row["time"],
                        "observed": row["targets"][result["target"]],
                        "predictions": {
                            label: forecast(actions[k]["model"], row, result["target"])
                            for label, k in plots.items()
                        },
                    }
                )
    render(root, result, panels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    with _lock(args.root):
        result = experiment(args.root, args.public)
        if args.report:
            make_report(args.root, args.public, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "reason": result.get("reason", result.get("nomination_reason")),
                "choice": result.get("choice", {}).get("reason"),
                "root": str(args.root),
            }
        )
    )


if __name__ == "__main__":
    main()
