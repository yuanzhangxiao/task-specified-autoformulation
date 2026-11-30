"""Screen generic initial-excursion families on the frozen T2 equilibrium model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import equilibrium_nomination as nomination
from autoformalism.research import equilibrium_revision as generic
from scripts import run_t2_basal_equilibrium as metrics
from scripts import select_t2_undershoot_gain as prior
from scripts import t2_insulin_undershoot_fits as base

DEFAULT = metrics.prior.ROOT / "output/t2-sequence-revision-20261130"
GAINS = (0.25, 1.0, 4.0, 16.0)
DURATIONS = (0.01, 0.03, 0.1)
POLICIES = ("parent", "nmse", "ordered")
TOLERANCE = 1.0  # Previously used public insulin resolution, pmol/L.
GUARD = 0.05


def t2_graph() -> dict:
    """Describe the balances and allowed inputs at initialization."""
    rates = [base.MEAL, base.INFUSION]
    return {
        "I": {
            "kind": "relaxation",
            "nonnegative": True,
            "active": "modulated",
            "sources": ["Gp", "Gt", "EGP", "Uii", *rates],
        },
        "Gp": {
            "kind": "relaxation",
            "nonnegative": True,
            "active": "other",
            "sources": ["Gt", "EGP", base.MEAL],
        },
        "U": {
            "kind": "algebraic",
            "nonnegative": True,
            "active": "other",
            "sources": ["Gp", "Gt", "Uii"],
        },
    }


def forecast_inputs(row: dict) -> dict:
    """Return public forcings and the two observed target initials."""
    return {k: row[k] for k in ("trajectory_id", "time", "auxiliaries", "inputs")} | {
        "targets": {k: [row["targets"][k][0]] for k in ("Gp", "I")}
    }


def evidence(parent: dict, rows: list[dict]) -> list[dict]:
    """Form the general nominator's training evidence from untouched parent rollouts."""
    records = []
    for row in rows:
        predicted = base.predict(parent, forecast_inputs(row))
        stop = metrics._fasting_stop(
            row["inputs"][base.MEAL], row["inputs"][base.INFUSION]
        )
        records.append(
            {
                "trajectory_id": row["trajectory_id"],
                "time": row["time"],
                "quiet_until": float(row["time"][max(0, stop - 1)]),
                "rest": all(not np.any(v) for v in row["inputs"].values()),
                "observed": row["targets"] | row["auxiliaries"] | row["inputs"],
                "predicted": predicted,
            }
        )
    return records


def candidate_grid(nominations: dict, events: list[dict]) -> list[dict | None]:
    """Skip gates with zero activation on the fitting cohort."""
    span = float(np.median([e["time"][-1] - e["time"][0] for e in events]))
    candidates = [None]
    for target, note in sorted(nominations.items()):
        for rev in note["revisions"]:
            if rev["kind"] != "pulse":
                continue
            cal = note["calibration"]
            source, direction = rev["source"], rev["direction"]
            ref, scale = cal["references"][source], cal["source_scales"][source]
            if not any(
                direction * (e["observed"][source][0] - ref) / scale > 1e-8
                for e in events
            ):
                continue
            candidates.extend(
                {"target": target, "revision": rev, "gain": gain, "tau": span * d}
                for gain in GAINS
                for d in DURATIONS
            )
    return candidates


def predict(endpoint: dict, row: dict) -> dict:
    """Propagate the insulin pulse and downstream action/disposal."""
    parent, choice = endpoint["parent"], endpoint["choice"]
    allowed = forecast_inputs(row)
    if choice is None:
        return base.predict(parent, allowed)
    target = choice["target"]
    if target not in ("I", "Gp") or choice["revision"]["kind"] != "pulse":
        raise ValueError("The T2 adapter supports a pulse on a relaxation")
    rev = generic.Revision(**choice["revision"])
    if rev.source not in t2_graph()[target]["sources"]:
        raise ValueError("Undeclared pulse source")
    stats, p = parent["normalizers"], parent["parameters"]
    f = base.ode._forcing([allowed], stats, parent["substeps"])
    time = np.linspace(row["time"][0], row["time"][-1], f.gt.shape[1])
    init = (allowed["targets"] | allowed["inputs"] | allowed["auxiliaries"])[
        rev.source
    ][0]
    q = generic.pulse_drive(
        rev,
        time,
        float(init),
        generic.Calibration(**endpoint["calibration"]),
        choice["gain"],
        choice["tau"],
    )
    gm, gs = stats["Gp"]
    im, ins = stats["I"]
    meal = base.ode._lag(f.meal, np.zeros(1), np.exp(p["log_tau_meal"]), f.dt)
    g_drive = gm + gs * (
        p["g_offset"] + p["g_tissue"] * f.gt + p["g_egp"] * f.egp + p["g_meal"] * meal
    )
    gp = base.ode._lag(
        np.maximum(0, g_drive) + (q if target == "Gp" else 0),
        f.g0,
        np.exp(p["log_tau_glucose"]),
        f.dt,
    )[0]
    g_z = (gp - gm) / gs
    supply = im + ins * (
        p["i_offset"]
        + p["i_egp"] * f.egp
        + p["i_meal"] * f.meal
        + p["i_infusion"] * f.infusion
        + p["i_glucose"] * g_z
    )
    deficit = np.maximum((parent["fasting_glucose"] - gp) / gs, 0)
    floor = parent["basal_level"] * np.exp(-p["suppression_gain"] * deficit)
    insulin = base.ode._lag(
        np.maximum(floor, supply) + (q if target == "I" else 0),
        f.i0,
        np.exp(p["log_tau_insulin"]),
        f.dt,
    )[0]
    action = base.ode._lag(
        ((insulin - im) / ins)[None, :],
        (f.i0 - im) / ins,
        np.exp(p["log_tau_action"]),
        f.dt,
    )[0]
    um, us = stats["U"]
    disposal = (
        um
        - stats["Uii"][0]
        + us
        * (
            p["d_offset"]
            + p["d_glucose"] * ((gp - gm) / gs)
            + p["d_tissue"] * f.gt[0]
            + p["d_action"] * action
        )
    )
    result = {
        "Gp": gp[:: f.substeps],
        "I": insulin[:: f.substeps],
        "U": (f.uii[0] + np.maximum(disposal, 0))[:: f.substeps],
    }
    if (
        not np.all(np.isfinite(list(result.values())))
        or np.min(list(result.values())) < -1e-8
    ):
        raise ValueError("Invalid sequence forecast")
    return result


def score(endpoint: dict, rows: list[dict], variances: dict) -> dict:
    """Score all public targets and compare same-time predictions at the extrema."""
    records = {}
    for row in rows:
        pred = predict(endpoint, row)
        t, obs = row["time"], row["targets"]
        rates = row["inputs"]
        main = metrics.meal.event_metrics(t, rates[base.MEAL], obs, pred, variances)
        main.update(
            metrics.fasting_metrics(
                t, rates[base.MEAL], rates[base.INFUSION], obs["I"], pred["I"]
            )
        )
        curve = generic.ordered_excursion(
            t, obs["I"], pred["I"], endpoint["parent"]["basal_level"], TOLERANCE
        )
        if curve["observed_sequence"]:
            peak, dip = curve["observed_peak_index"], curve["observed_dip_index"]
            y0, level = obs["I"][0], endpoint["parent"]["basal_level"]
            peak_scale = max(TOLERANCE, obs["I"][peak] - y0)
            dip_scale = max(TOLERANCE, min(y0, level) - obs["I"][dip])
            curve.update(
                {
                    "at_peak": float(pred["I"][peak]),
                    "at_dip": float(pred["I"][dip]),
                    "actual_peak": float(obs["I"][peak]),
                    "actual_dip": float(obs["I"][dip]),
                    "peak_time": float(t[peak]),
                    "dip_time": float(t[dip]),
                    "sequence_loss": float(
                        0.5
                        * (
                            abs(pred["I"][peak] - obs["I"][peak]) / peak_scale
                            + abs(pred["I"][dip] - obs["I"][dip]) / dip_scale
                        )
                    ),
                }
            )
        records[row["trajectory_id"]] = main | {"sequence": curve}
    return records


def summarize(events: dict) -> dict:
    """Report event-equal whole forecasts and conditional ordered-sequence outcomes."""
    main = metrics.summarize_events(events)
    seq = [r["sequence"] for r in events.values()]
    witnesses = [s for s in seq if s["observed_sequence"]]
    return main | {
        "observed_sequences": len(witnesses),
        "captured_sequences": sum(bool(s["predicted_sequence"]) for s in witnesses),
        "false_sequences": sum(
            bool(s["predicted_sequence"]) for s in seq if not s["observed_sequence"]
        ),
        "sequence_loss": float(np.mean([s["sequence_loss"] for s in witnesses]))
        if witnesses
        else None,
    }


def select(candidates: list[dict], parent_missing: bool) -> dict:
    """Select on a common grid and abstain when repair lacks evidence."""
    if not candidates or candidates[0]["choice"] is not None:
        raise ValueError("Require an unchanged first candidate")
    ref = candidates[0]["metrics"]

    def guarded(m):
        return (
            all(
                ref[k] is None or m[k] <= (1 + GUARD) * ref[k] + 1e-10
                for k in ("nmse", "fasting_mae", "rise_mae")
            )
            and m["false_sequences"] <= ref["false_sequences"]
        )

    indices = range(len(candidates))
    nmse = min(indices, key=lambda i: candidates[i]["metrics"]["nmse"])
    ordered = 0
    if parent_missing and ref["sequence_loss"] is not None:
        eligible = [i for i in indices if guarded(candidates[i]["metrics"])]
        ordered = min(
            eligible,
            key=lambda i: (
                -candidates[i]["metrics"]["captured_sequences"],
                candidates[i]["metrics"]["sequence_loss"],
            ),
        )
    return {"parent": 0, "nmse": nmse, "ordered": ordered}


def bind(parent: dict, choice: dict | None, nominations: dict) -> dict:
    return {
        "parent": parent,
        "choice": choice,
        "calibration": nominations[choice["target"]]["calibration"] if choice else None,
    }


def choose(
    panel: str,
    parent: dict,
    fit: list[dict],
    selection: list[dict],
    variances: dict,
    plan: str,
    dest: Path,
) -> dict:
    """Lock all candidate selection scores per episode and reuse them on restart."""
    path = dest / "selection" / (panel + ".json")
    inputs = {
        "plan": plan,
        "parent": content_sha256(parent),
        "fit": [r["trajectory_id"] for r in fit],
        "selection": [r["trajectory_id"] for r in selection],
    }
    if path.exists():
        result = sealed_read(path)
        if result["inputs"] != inputs:
            raise ValueError("Selection identity differs")
        return result
    training = evidence(parent, fit)
    notes = nomination.nominate_equations(
        t2_graph(), training, tolerances={"I": TOLERANCE}
    )
    trials = []
    for choice in candidate_grid(notes, training):
        model = bind(parent, choice, notes)
        records = score(model, selection, variances)
        if choice is None:
            missing = any(r["sequence"]["missing_rise"] for r in records.values())
        trials.append({"choice": choice, "metrics": summarize(records)})
    choices = select(trials, missing)
    return sealed_write(
        path,
        {
            "inputs": inputs,
            "nominations": notes,
            "choices": choices,
            "candidates": trials,
            "fit_parent_forecasts": len(fit),
            "selection_event_forecasts": len(trials) * len(selection),
        },
    )


def _model_for_policy(parent, lock, policy):
    return bind(
        parent,
        lock["candidates"][lock["choices"][policy]]["choice"],
        lock["nominations"],
    )


def run(root: Path, dest: Path) -> dict:
    """Freeze the parent, budgets and choices before fold assessment."""
    rows = base.load_rows()
    trial = sealed_read(root / "plan.json")
    inherited = sealed_read(root / "choices.json")
    exported = sealed_read(root / "fixed-gain/model.json")
    if (
        trial["training_sha256"] != content_sha256(rows)
        or exported["inputs"]["training_plan"] != trial["artifact_sha256"]
        or inherited["plan_sha256"] != trial["artifact_sha256"]
        or set(exported["endpoint"]["fit_ids"]) != set(rows)
        or exported["endpoint"]["parameters"]["suppression_gain"] != 1
    ):
        raise ValueError(
            "Training data or source choices differ from frozen T2 campaign"
        )
    files = [
        Path(f)
        for f in (
            __file__,
            prior.__file__,
            base.__file__,
            base.ode.__file__,
            metrics.__file__,
            metrics.meal.__file__,
            generic.__file__,
            nomination.__file__,
        )
    ]
    plan = sealed_write(
        dest / "plan.json",
        {
            "protocol": "t2-ordered-excursion-1",
            "source_plan": trial["artifact_sha256"],
            "source_choices": inherited["artifact_sha256"],
            "training_model": exported["artifact_sha256"],
            "code": {f.name: metrics.prior._hash(f) for f in files},
            "graph": t2_graph(),
            "gains": list(GAINS),
            "duration_fractions": list(DURATIONS),
            "guard": GUARD,
            "tolerance": TOLERANCE,
            "selection": (
                "Rank by captured sequence count then normalized peak and dip errors. "
                "Guard mean NMSE, fasting and meal rise MAE and false sequences. "
                "Abstain without a fitting nomination or a missed selection rise."
            ),
            "parameter_budget": "Frozen parent, one grid per eligible oriented source",
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    models, choices, scales = {}, {}, {}
    for ep in inherited["episodes"]:
        ids = ep["fit_ids"] + ep["selection_ids"] + ep["assessment_ids"]
        if (
            set(ids) != set(rows)
            or len(ids) != len(set(ids))
            or [len(ep[k]) for k in ("fit_ids", "selection_ids", "assessment_ids")]
            != [8, 4, 4]
        ):
            raise ValueError("Require disjoint training roles of size 8/4/4")
        panel = sealed_read(root / "panels" / (ep["panel"] + ".json"))
        if panel["artifact_sha256"] != inherited["panels"][ep["panel"]]:
            raise ValueError("Changed inherited fit panel")
        parent = prior.source_endpoint(root, ep, panel, rows)
        if parent is None:
            raise ValueError("No qualified source parent")
        parent = parent | {
            "parameters": parent["parameters"] | {"suppression_gain": 1.0}
        }
        key = ep["episode"]
        models[key], scales[key] = parent, panel["scales"]["variances"]
        choices[key] = choose(
            key,
            parent,
            [rows[i] for i in ep["fit_ids"]],
            [rows[i] for i in ep["selection_ids"]],
            scales[key],
            plan["artifact_sha256"],
            dest,
        )
    full = exported["endpoint"]
    full_var = {k: s * s for k, s in full["scales"].items()}
    training = [rows[k] for k in sorted(rows)]
    full_choice = choose(
        "full", full, training, training, full_var, plan["artifact_sha256"], dest
    )
    lock = sealed_write(
        dest / "choices.json",
        {
            "plan": plan["artifact_sha256"],
            "episodes": {k: v["artifact_sha256"] for k, v in choices.items()},
            "full": full_choice["artifact_sha256"],
        },
    )
    for policy, filename in [("ordered", "model.json"), ("nmse", "nmse-model.json")]:
        sealed_write(
            dest / filename,
            {
                "plan": plan["artifact_sha256"],
                "choices": lock["artifact_sha256"],
                "policy": policy,
                "endpoint": _model_for_policy(full, full_choice, policy),
                "fit_ids": sorted(rows),
                "training_parent": exported["artifact_sha256"],
            },
        )
    policies = {p: {} for p in POLICIES}
    unique_rollouts = 0
    for ep in inherited["episodes"]:
        key = ep["episode"]
        rec = choices[key]
        cache = {}
        for policy in POLICIES:
            i = rec["choices"][policy]
            if i not in cache:
                cache[i] = score(
                    _model_for_policy(models[key], rec, policy),
                    [rows[j] for j in ep["assessment_ids"]],
                    scales[key],
                )
                unique_rollouts += len(cache[i])
            if set(policies[policy]) & set(cache[i]):
                raise ValueError("Duplicated outer assessment event")
            policies[policy].update(cache[i])
    if any(set(p) != set(rows) for p in policies.values()):
        raise ValueError("Incomplete outer assessment coverage")
    return sealed_write(
        dest / "summary.json",
        {
            "choices": lock["artifact_sha256"],
            "policies": {
                p: {"metrics": summarize(v), "events": v} for p, v in policies.items()
            },
            "selection_event_forecasts": sum(
                v["selection_event_forecasts"] for v in choices.values()
            ),
            "distinct_assessment_event_forecasts": unique_rollouts,
            "full_selection_event_forecasts": full_choice["selection_event_forecasts"],
            "optimizer_calls": 0,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=prior.trial.DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    with _lock(args.output):
        result = run(args.root, args.output)
    print(
        json.dumps({p: a["metrics"] for p, a in result["policies"].items()}, indent=2)
    )


if __name__ == "__main__":
    main()
