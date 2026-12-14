"""Replay the training-only lag challenge and assess evidence for a state."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import multifeature_assessment as audit
from autoformalism.research import response_memory as memory
from autoformalism.research import response_memory_diagnostics as explanation
from autoformalism.staged_topology import content_hash
from scripts import assess_multifeature_refit as previous
from scripts import continue_response_memory as recovery
from scripts import report_feature_refit as original
from scripts import run_response_memory as fit
from scripts.run_public_cstr_discovery import checkpoint


def _describe(params: dict) -> dict:
    """Separate signed contributions from fitted timescales at search limits."""
    tau = float(np.exp(-params[memory.RATE]))
    gain = params[memory.GAIN]
    if not np.isfinite([tau, gain]).all() or not (
        memory.MIN_MINUTES - 1e-8 <= tau <= memory.MAX_MINUTES + 1e-8
    ):
        raise ValueError("Outside the memory rate box")
    return {
        "gain": gain,
        "minutes": tau if gain else None,
        "near_bound": bool(
            tau <= 1.01 * memory.MIN_MINUTES or tau >= 0.99 * memory.MAX_MINUTES
        ),
    }


def rate_information(screen: dict) -> dict:
    """Measure the uniquely visible part of the fitted log-rate sensitivity.

    Project out other locally free coefficients using the existing checked
    rollout Jacobian. This is descriptive, with bound coordinates held fixed.
    """
    info = {"held_at_bounds": screen["at_bounds"]}
    if screen["unreliable"]:
        return info | {"status": "unreliable", "directions": screen["unreliable"]}
    if memory.RATE in screen["at_bounds"]:
        return info | {"status": "rate_at_bound"}
    col = screen.get("columns", {}).get(memory.RATE)
    if col is None:
        return info | {"status": "unavailable"}
    unit = screen["units"][memory.RATE]
    rms = col["prediction_rms"] / unit
    visible = col["after_nuisance_rms"] / unit
    if not np.isfinite([rms, visible]).all() or not 0 <= visible <= rms + 1e-10:
        raise ValueError("Invalid rate sensitivity")
    return info | {
        "status": "local" if rms > 1e-12 else "flat",
        "prediction_rms_per_log_rate": rms,
        "conditional_rms_per_log_rate": visible,
        "fraction_remaining": visible / rms if rms > 1e-12 else None,
    }


def _endpoint(problem, params: dict) -> dict:
    """Recenter an assessment-only screen without shifting the original bounds."""
    from copy import copy

    model = copy(problem)
    lower, upper = model.decode(model.lo), model.decode(model.hi)
    model.origin = model.e.vector(params)
    model.lo, model.hi = model.encode(lower), model.encode(upper)
    return rate_information(model.screen())


def _review(case, source, shots, event):
    """Replay the same coupled graph at both starts and the original vector."""
    if source != fit.CONTROL:
        case = memory.child(case, source, fit.STARTS["retained"])
    inputs, prior = case
    search = fit.pilot.original.source.runner.search
    obj = search.prepare(*inputs, search.SETTINGS["seed"])
    e = obj.engine
    e.set_resolution(prior["fit"]["rk4_substeps"])
    if source != fit.CONTROL:
        screen = previous._Interior(obj, prior["fit"]["parameters"], "shape")
        memory.bound(screen)
    _, base = e.replay({"parameters": prior["fit"]["parameters"]})
    meals = fit.pilot.joint.windows(e.train, base["curves"])
    baseline = next(m for m in meals if m.key == event)
    original_drive = explanation.explain(
        e, event, audit.measure(baseline, baseline.original), prior["fit"]["parameters"]
    )
    records = {}
    for mode in fit.MODES:
        attempts = {}
        for key, run in shots.items():
            shot = run["trials"][mode]
            terminal = None
            if shot["success"] and shot["terminal"] is not None:
                terminal = {"parameters": shot["terminal"]}
                e.replay(terminal)
            attempts[key] = shot | {
                "terminal": terminal,
                "stop": shot["stop"] if shot["success"] else "solver_limit",
            }
        report = previous.old._review(inputs, prior, attempts)
        report["timing_only"] = report.pop("supported")
        for key, b in report["branches"].items():
            shot = shots[key]["trials"][mode]
            b["solver_message"] = shot["stop"]
            if b.get("nmse") is None:
                continue
            params = shot["parameters"]
            fitted, data = e.replay({"parameters": params})
            b["parameters"] = params
            b["shape"] = audit.audit(meals, data["curves"], base["nmse"], data["nmse"])
            b["per_target"] = data["per_target"]
            if b["passed"]:
                b["drive"] = explanation.explain(
                    e, event, b["shape"]["events"][event]["new"], params
                )
            if source != fit.CONTROL:
                b["lag"] = _describe(params)
                if memory.STATE not in fitted["effective_sources"]["I"]:
                    b["shape"]["issues"].append("inactive_lag")
                elif (
                    b["passed"] and shot["success"] and b["attempt"]["terminal_matches"]
                ):
                    b["lag"]["sensitivity"] = _endpoint(screen, params)
        records[mode] = report
    return {
        "formula": e.formula["equations"],
        "initializers": e.formula["initializers"],
        "original_per_target": base["per_target"],
        "original_drive": original_drive,
        "trials": records,
    }


def decision(records: dict, event: str) -> dict:
    """Separate a repeated numerical repair from identifying a particular lag."""
    reports = {}
    diagnostics = {}
    for source, result in sorted(records.items()):
        for mode, report in sorted(result["trials"].items()):
            role = "parent" if source == fit.CONTROL else f"edited-{source}"
            label = f"{role}-{mode}"
            reports[label] = report
            branches = [report["branches"][s] for s in fit.STARTS]
            if not report["paired_stop"] or not all(
                b["passed"] and b["regressions"] == [] and b.get("shape")
                for b in branches
            ):
                diagnostics[label] = {"status": "unresolved"}
                continue
            peak = [b["shape"]["events"][event]["new"] for b in branches]
            d = {
                "status": "replayed",
                "peak_minutes": [m["peak_min"] for m in peak],
                "observed_changes": peak[0]["observed_changes"],
                "predicted_changes": [m["predicted_changes"] for m in peak],
                "both_still_falling": all(m["predicted_changes"][0] < 0 for m in peak),
            }
            if source != fit.CONTROL:
                lags = [b["lag"] for b in branches]
                d["lags"] = lags
                d["consistent_gain_direction"] = lags[0]["gain"] * lags[1]["gain"] > 0
                times = [lag.get("minutes") for lag in lags]
                d["timescale_ratio"] = max(times) / min(times) if all(times) else None
            diagnostics[label] = d
    if not any(k.startswith("parent-") for k in reports):
        raise ValueError("Missing unchanged control")
    verdict = audit.recommend(reports)
    if verdict["action"] == "review_edit":
        d = diagnostics[verdict["choice"]]
        verdict["text"] += " The response timescale requires separate assessment."
        if not d["consistent_gain_direction"]:
            verdict["text"] += " The fitted lag contributions disagree in sign."
    elif verdict["action"] == "retain_original":
        edits = [v for k, v in diagnostics.items() if k.startswith("edited-")]
        valid = [v for v in edits if v["status"] == "replayed"]
        if valid:
            n = sum(d["both_still_falling"] for d in valid)
            verdict["text"] += (
                f" For {event}, both starts still predict a decline before the "
                f"observed peak in {n} of {len(valid)} replayed lag comparisons."
            )
    drive = records[fit.CONTROL].get("original_drive")
    if drive:
        verdict["original_drive"] = drive
        rise = drive["rise"]
        shifts = rise["source_changes"]
        leading = max(shifts, key=lambda name: abs(shifts[name]))
        start, stop = rise["minutes"]
        verdict["text"] += (
            f" From minute {start:g} to {stop:g} the observed change was "
            f"{rise['observed_change']:+.1f} and the original prediction changed "
            f"by {rise['predicted_change']:+.1f}. The largest change in the original "
            f"insulin drive came from {leading} ({shifts[leading]:+.1f})."
        )
        if verdict["action"] == "retain_original":
            verdict["text"] += (
                " An extra state is unconfirmed. Check for a reversal before "
                "the peak and protect the smaller meal responses."
            )
    return verdict | {"event": event, "evidence": diagnostics}


def _finish(root, name, source, case, shots):
    """One final bounded step for continuing, still unsettled terminal iterates."""
    previous_search = sealed_read(root / "polish" / "plan.json")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    updated = {}
    for start, run in shots.items():
        trials = run["trials"].copy()
        for mode, trial in trials.items():
            if trial["terminal"] is None or (
                trial["success"] and trial["parameters"] == trial["terminal"]
            ):
                continue
            label = f"{name}-{source}-{start}-{mode}"
            path = root / "polish" / "attempts" / f"{label}.json"
            last = sealed_read(path)["result"].get("result")
            if (
                not last
                or not last["terminal"]
                or last["terminal"] != trial["terminal"]
            ):
                continue
            final = checkpoint(
                root / "final",
                label,
                content_hash([digest, previous_search, label, trial]),
                partial(
                    recovery._polish,
                    case,
                    source,
                    fit.STARTS[start],
                    mode,
                    trial["terminal"],
                ),
            )
            trials[mode] = recovery.select(trial, final)
        updated[start] = run | {"trials": trials}
    return updated


def _job(args):
    root, key, name, source, case, shots, event = args
    shots = _finish(root, name, source, case, shots)
    return (
        name,
        source,
        checkpoint(
            root / "reviews",
            f"{name}-{source}",
            content_hash([key, name, source, shots, event]),
            partial(_review, case, source, shots, event),
        ),
    )


def run(root: Path, workers: int):
    """Resume from authenticated trial receipts before interpreting any change."""
    source = recovery.run(root, workers)
    with _lock(root):
        cases = fit.intake()
        upstream = sealed_read(fit.pilot.ROOT / "assessment" / "summary.json")
        plan = sealed_write(
            root / "review-plan.json",
            {
                "results": source["artifact_sha256"],
                "code": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "explanation": hashlib.sha256(
                    Path(explanation.__file__).read_bytes()
                ).hexdigest(),
            },
        )
        tasks = []
        for (name, driver), (case, _) in cases.items():
            shots = {s: source["runs"][f"{name}-{driver}-{s}"] for s in fit.STARTS}
            event = upstream["feedback"][name]["proposal_request"]["event"]
            tasks.append(
                (root, plan["artifact_sha256"], name, driver, case, shots, event)
            )
        results = {}
        with ProcessPoolExecutor(workers) as pool:
            for name, driver, record in pool.map(_job, tasks):
                results.setdefault(name, {})[driver] = record
        decisions = {
            k: decision(v, upstream["feedback"][k]["proposal_request"]["event"])
            for k, v in results.items()
        }
        return sealed_write(
            root / "summary.json",
            {"plan": plan["artifact_sha256"], "models": results, "feedback": decisions},
        )


def plot(root: Path, summary: dict):
    """Show the two initializations separately, without picking a winning start."""
    from scripts.report_response_memory import render

    name = original.KEY
    case = fit.intake()[name, fit.CONTROL][0]
    base = original._curves(case, case[1]["fit"]["parameters"])
    events = case[1]["branches"][0]["timing"]["events"]
    plots = {}
    for mode, title in (("shape", "Curve fit"), ("gap", "Timing fit")):
        for start, minutes in fit.STARTS.items():
            curves = {"Original": base}
            for driver in memory.SOURCES:
                trial = summary["models"][name][driver]["trials"][mode]
                b = trial["branches"][start]
                if (
                    not b["passed"]
                    or not b["attempt"]["terminal_matches"]
                    or b["attempt"]["stop"] == "solver_limit"
                    or b["lag"]["minutes"] is None
                ):
                    continue
                new = memory.child(case, driver, minutes)
                curves[driver] = original._curves(new, b["parameters"])
            if len(curves) > 1:
                path = root / f"insulin-{mode}-{start}.png"
                render(
                    curves, events, path, label=f"{title}   ·   {minutes:g} min start"
                )
                plots[path.name] = list(curves)
    return plots


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=fit.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    result = run(args.root, args.workers)
    for name, rec in result["feedback"].items():
        print(name, rec["action"], rec["text"])
    print(result["artifact_sha256"], plot(args.root, result))
