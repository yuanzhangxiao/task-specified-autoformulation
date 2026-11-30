"""Transfer a published relaxation equation to a measured reactor auxiliary.

Only public training events are used. The reactor and basin adapters describe
the source graphs; the common evidence interpreter nominates each equation edit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from autoformalism.benchmarks.audited_release import read_seal, seal
from autoformalism.research.equilibrium_graph import graph_from_candidate
from autoformalism.research.equilibrium_nomination import nominate_equations
from autoformalism.research.equilibrium_revision import (
    Revision,
    calibrate,
    resting_drive,
)
from scripts.basin_function_family import formula as basin_formula

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "output/foundation-start-v2/source-ntm_yosm/public-release/public"
CSTR = "phase_c_cstr_controlled_reactor_mechanism_canonical_named_easy_reset_v1"
BASIN = "phase_c_detention_coupled_noise0_v1"
ARCHIVE = (
    ROOT / "output/iclr-cstr-hard-120b-2358467/reference_20b/frozen/frozen_models.json"
)
MODEL = "9ce7e520cedd1e5776c3fcb817fc682ef13f0e12848b85e3b22428730675b486"
HARD_TRAIN = (
    ROOT
    / "output/iclr-anchors-2337694-work/analyst/phase-c-public"
    / CSTR.replace("easy_reset", "hard_reset")
    / "train.json"
)
DEFAULT = ROOT / "output/equilibrium-family-portability-20261130/portability.json"
GAINS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def partition(rows):
    """Reserve four ID-hash-selected training trajectories before tuning."""
    ids = [r["trajectory_id"] for r in rows]
    if len(set(ids)) != len(ids) or any(not key.startswith("train_") for key in ids):
        raise ValueError("Expected distinct training events")
    if len(ids) <= 4:
        raise ValueError("Insufficient events for four internal holdouts")
    reserve = set(
        sorted(ids, key=lambda name: hashlib.sha256(name.encode()).digest())[:4]
    )
    return (
        [r for r in rows if r["trajectory_id"] not in reserve],
        [r for r in rows if r["trajectory_id"] in reserve],
    )


def reference_events(rows):
    """Accept constant external controls only when their reference levels agree."""
    constants = {}
    for row in rows:
        inputs = row["external_inputs"]
        if inputs and all(np.ptp(v) == 0 for v in inputs.values()):
            constants[row["trajectory_id"]] = tuple(
                sorted((k, v[0]) for k, v in inputs.items())
            )
    return set(constants) if len(set(constants.values())) == 1 else set()


def forecast(row, target, source, tau, revision=None, cal=None, gain=0.0, refine=4):
    """Propagate from one initial observation, using only the declared forcing."""
    t = np.asarray(row["time"])
    u = np.asarray(row["external_inputs"][source])
    y0 = row["auxiliaries"][target][0]
    if tau <= 0 or np.any(u < 0) or y0 < 0:
        raise ValueError(
            "Positive lag audit requires nonnegative forcing and initial value"
        )
    steps = np.diff(t)
    if np.any(steps <= 0) or not np.allclose(steps, steps[0]):
        raise ValueError("This replay expects the archived uniform observation grid")
    dense = np.linspace(t[0], t[-1], (len(t) - 1) * refine + 1)
    u = np.interp(dense, t, u)
    if revision is not None:
        u = np.maximum(u, resting_drive(revision, u, cal, gain))
    step = steps[0] / (refine * tau)
    a, q = np.exp(-step), -np.expm1(-step) / step
    y, _ = lfilter([1 - q, q - a], [1, -a], u, zi=[y0 - (1 - q) * u[0]])
    return y[::refine]


def evaluate(rows, target, source, tau, rev=None, cal=None, gain=0.0):
    """Pooled error relative to pooled mean, scoring only samples after time zero."""
    forecast_values = [
        forecast(r, target, source, tau, rev, cal, gain)[1:] for r in rows
    ]
    measured = np.concatenate([r["auxiliaries"][target][1:] for r in rows])
    errors = np.concatenate(forecast_values) - measured
    return float(np.mean(errors**2) / np.var(measured))


def cstr_audit(rows, candidate, tau_values):
    """Evaluate a frozen hard-task component on easy-task measured training events."""
    target = "Tj"
    rhs = next(e["rhs"] for e in candidate["state_equations"] if e["state"] == target)
    # Both temperatures are declared in kelvin in the public easy-task packet.
    inferred = graph_from_candidate(
        candidate,
        nonnegative_channels=[target, "Tjf"],
        available_sources=rows[0]["external_inputs"],
    )[target]
    if inferred["kind"] != "relaxation":
        raise ValueError("The frozen jacket component is not a recognized positive lag")
    (source,) = inferred["sources"]
    lag_name = inferred["time_constant"]
    tau = tau_values[lag_name]
    fit, holdout = partition(rows)
    controls = reference_events(fit)
    rest = [r["trajectory_id"] in controls for r in fit]
    cal = calibrate(
        [r["time"] for r in fit],
        [r["auxiliaries"][target] for r in fit],
        {source: [r["external_inputs"][source] for r in fit]},
        rest,
    )
    if cal is None:
        raise ValueError(
            "Expected reproducible stationary controls for the reactor example"
        )

    def screen(active, parent=None):
        graph = {target: inferred | {"active": active}}
        if active == "fixed":
            graph[target]["fixed_level"] = cal.level
        events = [
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "rest": flag,
                "observed": {
                    target: r["auxiliaries"][target],
                    source: r["external_inputs"][source],
                },
                "predicted": {target: forecast(r, target, source, tau, parent, cal)},
            }
            for r, flag in zip(fit, rest, strict=True)
        ]
        return nominate_equations(graph, events)[target]

    parent = screen("zero")
    nominated = [Revision(**entry) for entry in parent["revisions"]]
    fixed = Revision("fixed")
    screened_fixed = None
    if fixed in nominated:
        screened_fixed = screen("fixed", fixed)
        nominated += [Revision(**entry) for entry in screened_fixed["revisions"]]
    horizon = max(r["time"][-1] - r["time"][0] for r in fit)
    step = min(np.min(np.diff(r["time"])) for r in fit)
    # Include both almost instantaneous and almost constant trajectories.
    tau_grid = np.unique(np.r_[tau, np.geomspace(step / 10, horizon * 100, 11)])

    def compare(taus):
        fitted = []
        for rev in [None, *dict.fromkeys(nominated)]:
            gains = GAINS if rev and rev.kind == "modulated" else (0.0,)
            error, gain, chosen_tau = min(
                (evaluate(fit, target, source, trial_tau, rev, cal, g), g, trial_tau)
                for trial_tau in taus
                for g in gains
            )
            fitted.append(
                {
                    "revision": None if rev is None else asdict(rev),
                    "gain": gain,
                    "time_constant": chosen_tau,
                    "fit_nmse": error,
                }
            )
        selected = min(range(len(fitted)), key=lambda i: fitted[i]["fit_nmse"])
        for row in fitted:
            rev = None if row["revision"] is None else Revision(**row["revision"])
            row["internal_holdout_nmse"] = evaluate(
                holdout, target, source, row["time_constant"], rev, cal, row["gain"]
            )
        return {"scores": fitted, "selected_index": selected}

    fixed_fit = compare([tau])
    profiled = compare(tau_grid)
    return {
        "task": "20B CSTR-hard seed 1 jacket equation with easy training auxiliaries",
        "source_model": MODEL,
        "rhs": rhs,
        "fixed_parent_time_constant": tau,
        "target_sign_evidence": "Public easy prompt gives jacket temperature in K.",
        "fit_events": [r["trajectory_id"] for r in fit],
        "internal_holdout_events": [r["trajectory_id"] for r in holdout],
        "reference_events": sorted(controls),
        "calibration": asdict(cal),
        "initial_screen": parent,
        "fixed_screen": screened_fixed,
        "gain_grid": GAINS,
        **fixed_fit,
        "tau_grid": tau_grid.tolist(),
        "profiled_time_constant": profiled,
        "reference_forcing": {
            k: v[0]
            for k, v in next(
                r["external_inputs"] for r in fit if r["trajectory_id"] in controls
            ).items()
        },
        "jacket_initialization": "Measured Tj(0) in each easy event for every arm.",
        "operator_scope": (
            "This conditional replay permits the original jacket-feed source only."
        ),
        "scope": "Jacket-only conditional forecasts on a public training partition.",
    }


def basin_audit(rows):
    """Apply the same grammar to the archived downstream mass balance."""
    target = "h_down"
    eq = basin_formula(1.5, 1.5)["equations"][target]
    # The published component is a storage balance with a separate outlet;
    # represent the same protected state in the archived-candidate interface.
    candidate = {
        "candidate_id": "basin_balance",
        "parent_candidate_id": None,
        "states": [{"name": target, "kind": "observed"}],
        "state_equations": [{"state": target, "rhs": eq}],
        "parameters": [],
        "observation_mappings": [{"channel": target, "expression": target}],
    }
    graph = graph_from_candidate(
        candidate,
        nonnegative_channels=[target],
        protected_states=[target],
        available_sources=rows[0]["external_inputs"],
    )
    events = [
        {
            "trajectory_id": r["trajectory_id"],
            "time": r["time"],
            "rest": False,
            "observed": r["targets"],
            "predicted": {},
        }
        for r in rows
    ]
    result = nominate_equations(graph, events)[target]
    return {
        "equation": eq,
        "reference_events_with_constant_inputs": sorted(reference_events(rows)),
        "screen": result,
        "training_events": len(rows),
        "basis": "Balance with internal overflow, surveyed area and threshold outlet.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-root", type=Path, default=RELEASE)
    parser.add_argument("--frozen-models", type=Path, default=ARCHIVE)
    parser.add_argument("--hard-train", type=Path, default=HARD_TRAIN)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    archive = json.loads(args.frozen_models.read_text())
    parent = next(r for r in archive["rows"] if r.get("model_sha256") == MODEL)
    datasets = {}
    fingerprints = {}
    for name in (CSTR, BASIN):
        data = read_seal(args.public_root / name / "train.json")
        if data["name"] != "train":
            raise ValueError("Portability audit requires training packets")
        datasets[name], fingerprints[name] = data["rows"], data["fingerprint"]
    hard = read_seal(args.hard_train)
    if hard["name"] != "train":
        raise ValueError("Requires original hard training for overlap accounting")
    hard_rows = {r["trajectory_id"]: r for r in hard["rows"]}
    overlap = []
    for r in datasets[CSTR]:
        other = hard_rows.get(r["trajectory_id"])
        if other and all(
            other[k] == r[k] for k in ("time", "external_inputs", "targets")
        ):
            overlap.append(r["trajectory_id"])
    packet_files = [args.frozen_models, args.hard_train] + [
        args.public_root / name / "train.json" for name in (CSTR, BASIN)
    ]
    result = {
        "file_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in packet_files
        },
        "archived_parent_shared_event_ids": overlap,
        "hard_train_measures_jacket": any(
            "Tj" in r["auxiliaries"] for r in hard["rows"]
        ),
        "training_fingerprints": fingerprints,
        "reactor": cstr_audit(
            datasets[CSTR], parent["candidate"], parent["parameters"]
        ),
        "basin": basin_audit(datasets[BASIN]),
    }
    seal(args.output, json.loads(json.dumps(result, allow_nan=False)))
    print(args.output)


if __name__ == "__main__":
    main()
