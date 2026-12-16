"""Verify actual recovery terminals and isolate one timescale as a numerical control."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import fit_protection
from autoformalism.research import fit_recovery_stopping as stop
from autoformalism.research import insulin_rate_recovery as recovery
from autoformalism.research.insulin_rate_profile import (
    DRIVER,
    LABEL,
    MEAL,
    Profile,
    response,
)
from autoformalism.research.revision_search import PEAK_SHARE
from autoformalism.staged_topology import content_hash
from scripts import continue_pooled_pair, run_insulin_rate_recovery
from scripts.run_public_cstr_discovery import checkpoint


def profile_dose(study: Profile):
    """Hold the main decay fixed. Fit the administered driver on its only pair."""
    k, ell = study.rates
    u = study.forcing[-1:]

    def solve(rate):
        one, two, _ = response(k, rate, u)
        x = np.stack([one[0, 30:], two[0, 30:]], axis=-1)
        gain = np.linalg.lstsq(x, study.dose, rcond=None)[0]
        y = x @ gain
        return {
            "rate": float(rate),
            "pb1": float(gain[0]),
            "pg0": float(gain[1]),
            "at_peak": float(y[14]),
            "relative_rmse": float(
                np.linalg.norm(y - study.dose) / np.linalg.norm(study.dose)
            ),
        }

    fit = minimize_scalar(
        lambda t: solve(math.exp(t))["relative_rmse"],
        method="bounded",
        bounds=(math.log(0.0001), 0.0),
        options={"maxiter": 100, "xatol": 1e-10},
    )
    if not fit.success:
        raise ArithmeticError("Dose fit unresolved")
    return {
        "fixed": solve(ell),
        "independent": solve(math.exp(fit.x)),
        "calls": fit.nfev,
    }


def _split(spec, trial):
    """Diagnostic edit to the authenticated equations, outside the candidate menu."""
    g = deepcopy(spec["graph"])
    f = deepcopy(spec["formula"])
    g["sources"]["pz0"].remove(DRIVER)
    f["equations"]["pz0"] = f"-exp(pr0)*pz0+pg1*{MEAL}"
    g["variable_types"]["doseState"] = "differential"
    g["initializers"]["doseState"] = {"mode": "value", "scope": "shared_training"}
    g["sources"]["doseState"] = [DRIVER, "doseState"]
    f["initializers"]["doseState"] = "0"
    f["equations"]["doseState"] = f"{DRIVER}-exp(doseLogRate)*doseState"
    g["sources"]["I"].append("doseState")
    f["equations"]["I"] += "+pg0*doseState"
    f["parameters"]["doseLogRate"] = math.log(trial["rate"])
    return {
        "graph": g,
        "formula": f,
        "evidence": {
            k: deepcopy(spec["evidence"][k]) for k in ("offsets", "assignments")
        },
    }


def control(e, record, study):
    """Replay one altered graph with all non-dose coefficients frozen."""
    spec = _split(e.spec, {"rate": study.rates[1]})
    support = fitting.analyze_support(e.contract, spec, e.train)
    proof = fitting._diagnose(e.contract, spec, e.train)
    pairs = profile_dose(study)
    proposal = pairs["independent"]
    params = (
        study.anchor
        | {k: proposal[k] for k in ("pb1", "pg0")}
        | {"doseLogRate": math.log(proposal["rate"])}
    )
    engine = fitting._Engine(e.contract, spec, e.train, support, 100)
    engine.set_resolution(record["steps"])
    replay = engine.replay({"parameters": params})
    if replay is None:
        raise ValueError("Dose control failed replay")
    fit, checked = replay
    report = fitting._describe(engine, fit, checked)
    curves = checked["curves"]
    change = float(
        np.max(
            abs(
                stop.matrix(e, curves)[:, : 15 * 301]
                - stop.matrix(e, record["curves"])[:, : 15 * 301]
            )
        )
    )
    dose = recovery.summary(report)
    if change > 1e-8 or abs(dose["wave"] - proposal["relative_rmse"]) > 1e-6:
        raise ValueError("Analytic control and graph predictions differ")
    return {
        "scope": "Analyst-specified control. One training pair. Never promoted.",
        "structural_error": proof,
        "rates": pairs,
        "graph": spec["graph"],
        "formula": spec["formula"],
        "parameters": params,
        "summary": dose,
        "max_untreated_difference": change,
        "grid_gap": report["grid_gap"],
        "lost": {
            k: fit_protection.violations(record[k], report)
            for k in ("before", "report")
        },
        "curves": curves,
    }


def glucose_control(e, record, study, control_packet=None):
    """Profile only the existing glucose dose gain on the same difference."""
    if control_packet is None:
        spec, params, curves = e.spec, study.anchor, record["curves"]
    else:
        spec = _split(e.spec, {"rate": study.rates[1]})
        params, curves = control_packet["parameters"], control_packet["curves"]
    support = fitting.analyze_support(e.contract, spec, e.train)
    fitting._diagnose(e.contract, spec, e.train)
    engine = fitting._Engine(e.contract, spec, e.train, support, 100)
    engine.set_resolution(record["steps"])

    def contrast(rows, field):
        return (np.asarray(rows[15][field]["Gp"]) - rows[3][field]["Gp"])[30:]

    actual = contrast(curves, "observed")
    before = contrast(curves, "predicted")
    # In the authenticated formula auto0b2 only drives Gp. Its sensitivity
    # is a single stable convolution of the supplied rate.
    k = math.exp(params["auto0r"]) / 17.320508075688775
    kernel = response(k, k, study.forcing[-1:])[0][0, 30:]
    slope = k * 49.916093400742035 / 0.019502624032999398 * kernel
    step = float(slope @ (actual - before) / (slope @ slope))
    changed = params | {"auto0b2": params["auto0b2"] + step}
    replay = engine.replay({"parameters": changed})
    if replay is None:
        raise ValueError("Failed glucose replay")
    report = fitting._describe(engine, *replay)
    after = replay[1]["curves"]
    new = contrast(after, "predicted")
    if (
        np.max(abs(new - before - slope * step)) > 1e-6
        or after[:15] != curves[:15]
        or after[15]["predicted"]["I"] != curves[15]["predicted"]["I"]
    ):
        raise ValueError("Dose-gain reduction changed other responses")

    def error(delta):
        return float(np.linalg.norm(delta - actual) / np.linalg.norm(actual))

    return {
        "parameters": changed,
        "curves": after,
        "summary": recovery.summary(report),
        "old_gain": params["auto0b2"],
        "new_gain": changed["auto0b2"],
        "glucose_wave_before": error(before),
        "glucose_wave_after": error(new),
        "grid_gap": report["grid_gap"],
        "lost": {
            k: fit_protection.violations(record[k], report)
            for k in ("before", "report")
        },
    }


def fit_gains(base, columns, observed, rest, off, scales, caps):
    """Constrained least squares on three linear directions of the treated event."""
    signal = (observed - rest)[:, 30:]
    rows = np.arange(len(signal))
    idx = np.argmax(abs(signal), axis=1)
    peak = signal[rows, idx]
    energy = (signal**2).sum(axis=1)
    if np.any(energy == 0) or np.any(caps <= 0):
        raise ValueError("Uninformative comparison or unscaled event")

    def sums(e, j):
        return np.einsum("ij,ijk->ik", e, j)

    def evaluate(z):
        y = base + columns @ z
        err = y - observed
        residual = (y - off)[:, 30:] - signal
        jac = columns[:, 30:, :]
        wave = np.sum(residual**2, axis=1) / energy
        level = (residual[rows, idx] / peak) ** 2
        mse = np.sum(err[:, 1:] ** 2, axis=1)
        grad = 2 * sums(residual, jac) / energy[:, None]
        level_grad = 2 * jac[rows, idx] * (residual[rows, idx] / peak**2)[:, None]
        dmse = 2 * sums(err[:, 1:], columns[:, 1:, :])
        limit = (scales**2) * (observed.shape[1] - 1) * caps
        constraints = np.r_[
            0.495**2 - wave, 0.195**2 - level, 1.0 - 1.0e-5 - mse / limit
        ]
        gradients = -np.vstack((grad, level_grad, dmse / limit[:, None]))
        return (
            float(np.mean((1 - PEAK_SHARE) * wave + PEAK_SHARE * level)),
            np.mean((1 - PEAK_SHARE) * grad + PEAK_SHARE * level_grad, axis=0),
            constraints,
            gradients,
        )

    result = minimize(
        lambda z: evaluate(z)[:2],
        np.zeros(3),
        jac=True,
        method="SLSQP",
        constraints={
            "type": "ineq",
            "fun": lambda z: evaluate(z)[2],
            "jac": lambda z: evaluate(z)[3],
        },
        options={"ftol": 1e-10, "maxiter": 150},
    )
    if not result.success or min(evaluate(result.x)[2]) < -1e-8:
        raise ArithmeticError("Joint gain fit did not reach the requested accuracy")
    return result.x, result.nfev


def joint_control(e, record, study, ctrl):
    """Freeze the dose-only rate. Refit the three dose-only gains together."""
    spec = _split(e.spec, {"rate": study.rates[1]})
    support = fitting.analyze_support(e.contract, spec, e.train)
    fitting._diagnose(e.contract, spec, e.train)
    engine = fitting._Engine(e.contract, spec, e.train, support, 100)
    engine.set_resolution(record["steps"])
    params = ctrl["parameters"]

    def simulate(row, p):
        return engine.model.run([engine.records[row]], engine.vector(p))[0][0]

    base = simulate(15, params)
    off = simulate(3, params)
    observed, rest = [
        np.array([e.rows[i].targets[k] for k in e.names]) for i in (15, 3)
    ]
    # I and Gp are affine in these three gains at fixed rates. All other
    # events have zero administered input, so only event 015 can change.
    units = {"pb1": 1.0, "pg0": math.exp(params["doseLogRate"]), "auto0b2": 0.005}
    columns = np.stack(
        [simulate(15, params | {k: params[k] + h}) - base for k, h in units.items()],
        axis=-1,
    )
    caps = np.array(
        [
            min(
                fit_protection.limits(record[a])["events"]["train_015"][k]
                for a in ("before", "report")
            )
            for k in e.names
        ]
    )
    z, calls = fit_gains(base, columns, observed, rest, off, e.scale, caps)
    new = params | {
        k: float(params[k] + step * units[k]) for k, step in zip(units, z, strict=True)
    }
    replay = engine.replay({"parameters": new})
    if replay is None:
        raise ValueError("Joint control failed replay")
    report = fitting._describe(engine, *replay)
    curves = replay[1]["curves"]
    predicted = np.array([curves[15]["predicted"][k] for k in e.names])
    if (
        np.max(abs(base + columns @ z - predicted)) > 1e-5
        or curves[:15] != record["curves"][:15]
    ):
        raise ValueError("Dose subspace failed independent replay")
    pairs = [
        p
        for p in report["contrasts"]["pairs"]
        if p["on"] == "train_015" and p["off"] == "train_003"
    ]
    lost = {
        k: fit_protection.violations(record[k], report) for k in ("before", "report")
    }
    return {
        "scope": "Altered diagnostic graph. Three dose gains fitted on one event pair.",
        "calls": calls,
        "summary": recovery.summary(report),
        "grid_gap": report["grid_gap"],
        "pairs": pairs,
        "parameters": new,
        "curves": curves,
        "lost": lost,
        "both_pass": len(pairs) == 2
        and all(p["adequate"] for p in pairs)
        and not any(lost.values())
        and not report["reasons"],
    }


def endpoints(e, record, attempts):
    """Independently check solver terminal points without replacing checkpoints."""
    goal = recovery.challenge(e, record, recovery.CONFIRM)
    trials = []
    results = []
    for i, attempt in enumerate(attempts):
        raw = attempt["result"]
        stages = raw["runs"]
        end = stages[-1]["terminal"]
        if not end or len(stages) != 2:
            return {"status": "unconfirmed"}
        # Evaluate this endpoint as a distinct object, keeping the archived
        # retained-vs-terminal flags intact in the original campaign.
        actual = stages[-1] | {"parameters": end, "terminal_matches": True}
        a = recovery._record(e, record, i, attempt["start"], [stages[0], actual], goal)
        a["confirmed_from"] = content_hash(stages[0]["parameters"])
        if "report" not in a:
            return {"status": "replay_failed"}
        trials.append(a)
        results.append(
            recovery.summary(a["report"])
            | {
                "eligible": a["eligible"],
                "stop": a["stop"],
                "retained_was_terminal": raw["terminal_matches"],
                "loss": a["loss"],
                "excess_over_retained": a["loss"] - raw["loss"],
            }
        )
    return {
        "status": "replayed",
        "actual_endpoints": results,
        "comparison": stop.assess(
            e, trials, record["report"]["contrasts"]["pairs"], "joint"
        ),
    }


def run(source: Path, previous: Path, results: Path, root: Path):
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in (source, previous, results)
    ):
        raise ValueError("Separate diagnostic destination required")
    e, _, record, pin = continue_pooled_pair._load(source, previous, LABEL)
    study = Profile.from_training(e, record)
    recovery.verify(e, record, study)
    plan = sealed_read(results / "plan.json")
    report = sealed_read(results / "summary.json")
    attempts = [sealed_read(results / f"near-{i}.json") for i in range(2)]
    if (
        plan
        != run_insulin_rate_recovery._plan(pin)
        | {"artifact_sha256": plan["artifact_sha256"]}
        or any(v["plan"] != plan["artifact_sha256"] for v in [report, *attempts])
        or any(content_hash(a["start"]) != a["result"]["seed_hash"] for a in attempts)
        or recovery.report(e, record, [a["result"] for a in attempts])
        != report["protected"]
    ):
        raise ValueError("Changed training recovery")
    with _lock(root):
        stamp = sealed_write(
            root / "plan.json",
            {
                "protocol": "insulin-rate-control-1",
                "training_only": True,
                "script": content_hash(Path(__file__).read_text()),
                "parents": [a["artifact_sha256"] for a in [report, *attempts]],
            },
        )
        key = stamp["artifact_sha256"]
        terminal = checkpoint(
            root, "endpoints", key, lambda: endpoints(e, record, attempts)
        )
        ctrl = checkpoint(root, "dose-control", key, lambda: control(e, record, study))
        joint = checkpoint(
            root, "joint-gains", key, lambda: joint_control(e, record, study, ctrl)
        )
        glucose = {}
        for name, packet in (("shared", None), ("independent", ctrl)):
            g = checkpoint(
                root,
                "glucose-" + name,
                key,
                lambda p=packet: glucose_control(e, record, study, p),
            )
            glucose[name] = {
                k: v for k, v in g.items() if k not in {"curves", "parameters"}
            }
        return sealed_write(
            root / "summary.json",
            {
                "plan": key,
                "endpoints": terminal,
                "training_only": True,
                "glucose": glucose,
                "joint_gains": {k: v for k, v in joint.items() if k != "curves"},
                "control": {
                    k: v
                    for k, v in ctrl.items()
                    if k
                    not in {
                        "graph",
                        "formula",
                        "parameters",
                        "curves",
                        "structural_error",
                    }
                },
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "previous", "results", "root"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
