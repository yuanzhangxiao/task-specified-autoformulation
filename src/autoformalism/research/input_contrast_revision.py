"""Train-only, bounded revision of an omitted external drive in a coupled ODE.

A pair compares two real events, including changes in supplied auxiliaries.
A separate ablation varies only the input in the model. Neither identifies
the physical causal effect from a single intervention.
"""

from __future__ import annotations

import contextlib
from copy import deepcopy
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research import discovery_checks as checks
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash

FORMS = ("direct", "filtered", "both")
POLICY = {
    "max_relative_rmse": 0.5,
    "max_relative_peak_error": 0.2,
    "event_loss_factor": 1.1,
    "gain_calls": 100,
    "signal_floor_sd": 1e-6,
}


def matched_pairs(training: list[dict], driver: str) -> list[dict]:
    """Enumerate zero vs active pairs with common grid, context and initial data."""
    rows = sorted(solver._rows(training, "train"), key=lambda x: x.trajectory_id)
    if driver not in rows[0].inputs:
        raise ValueError("Expected an external input")
    result = []
    for a, b in combinations(rows, 2):
        if a.time != b.time or a.covariates != b.covariates:
            continue
        if any(a.inputs[k] != b.inputs[k] for k in a.inputs if k != driver) or any(
            data[k][0] != other[k][0]
            for data, other in [(a.auxiliaries, b.auxiliaries), (a.targets, b.targets)]
            for k in data
        ):
            continue
        if any(a.inputs[driver]) == any(b.inputs[driver]):
            continue
        ref, active = (a, b) if any(b.inputs[driver]) else (b, a)
        if active.inputs[driver][0] != 0:
            continue
        start = int(np.flatnonzero(active.inputs[driver])[0])
        result.append(
            {
                "off": ref.trajectory_id,
                "on": active.trajectory_id,
                "start": start,
                "changed_auxiliaries": sorted(
                    k for k in a.auxiliaries if a.auxiliaries[k] != b.auxiliaries[k]
                ),
            }
        )
    return result


def contrasts(pairs: list[dict], curves: list[dict], scales: dict) -> dict:
    """Score all targets in their own training SD, weighting whole pairs equally."""
    by_id = {r["trajectory_id"]: r for r in curves}
    report = {}
    for target, sd in sorted(scales.items()):
        entries = []
        for pair in pairs:
            x, y = by_id[pair["off"]], by_id[pair["on"]]
            i = pair["start"]
            truth, pred = [
                np.subtract(y[k][target], x[k][target])[i:]
                for k in ("observed", "predicted")
            ]
            j = int(np.argmax(abs(truth)))
            entries.append(
                {
                    **pair,
                    "peak_time": x["time"][i + j],
                    "observed": float(truth[j]),
                    "predicted": float(pred[j]),
                    "rmse": float(np.mean((truth - pred) ** 2) ** 0.5),
                    "rms": float(np.mean(truth**2) ** 0.5),
                }
            )
        if entries:
            report[target] = {
                "pairs": entries,
                "error_sd": float(
                    np.mean([(e["rmse"] / sd) ** 2 for e in entries]) ** 0.5
                ),
                "signal_sd": float(
                    np.mean([(e["rms"] / sd) ** 2 for e in entries]) ** 0.5
                ),
            }
    return report


def adequate(entry: dict, sd: float) -> bool:
    """Require both the full response and its largest measured change."""
    return bool(entry["pairs"]) and all(
        e["rms"] > POLICY["signal_floor_sd"] * sd
        and e["rmse"] <= POLICY["max_relative_rmse"] * e["rms"]
        and abs(e["predicted"] - e["observed"])
        <= POLICY["max_relative_peak_error"] * abs(e["observed"])
        for e in entry["pairs"]
    )


def diagnose(contract: dict, train: list[dict], parent: dict, audit: dict) -> dict:
    """Find a missing edge without naming a pair, time, driver or output."""
    solver._rows(train, "train")
    used = audit["features"]["external_inputs_by_target"]
    required = set(contract["required_inputs"])
    missing = required.difference(*used.values())
    addressed = {p["source"] for p in contract["required_paths"]}
    unknown = sorted(required - addressed)
    if not unknown and not missing:
        return {"status": "covered"}
    if len(unknown) != 1 or missing - set(unknown):
        return {"status": "abstain", "reason": "Expected one unassigned intervention"}
    (driver,) = unknown
    pairs = matched_pairs(train, driver)
    result = {"driver": driver, "missing": driver in missing, "pairs": pairs}
    report = contrasts(pairs, parent["curves"], parent["scales"])
    result["targets"] = report
    signals = [
        k for k, m in report.items() if m["signal_sd"] > POLICY["signal_floor_sd"]
    ]
    if not signals:
        return result | {"status": "abstain", "reason": "No informative matched pair"}
    # Rank by unexplained standardized energy. An already covered input
    # cannot qualify on the response of a different, well-predicted channel.
    target = min(signals, key=lambda k: (-report[k]["error_sd"], k))
    result["target"] = target
    if driver not in missing:
        if driver in used[target] and adequate(
            report[target], parent["scales"][target]
        ):
            return result | {"status": "covered"}
        return result | {
            "status": "abstain",
            "reason": "Existing route needs another edit",
        }
    return result | {"status": "revise"}


def edit(spec: dict, fit: dict, finding: dict, form: str, names: set[str]) -> dict:
    """Nest the parent at zero gain. A new filter starts at the initial input."""
    if finding["status"] != "revise" or form not in FORMS:
        raise ValueError("Expected a supported revision")
    driver, target = finding["driver"], finding["target"]
    equation = finding.get("equation", target)
    centered = "baseline" in finding
    drive = f"({driver}-({float(finding['baseline'])}))" if centered else driver
    child = deepcopy(spec)
    graph, formula = child["graph"], child["formula"]
    sources = graph["sources"]
    prefix = "revision"
    symbols = names | set(sources) | set(fit["parameters"])
    while any(s.startswith(prefix) for s in symbols):
        prefix += "x"
    formula["parameters"] = dict(fit["parameters"])
    free = []
    terms = []
    if form in ("direct", "both"):
        terms.append((driver, drive))
    if form in ("filtered", "both"):
        state, rate = prefix + "Z", prefix + "LogRate"
        free.append(rate)
        graph["variable_types"][state] = "differential"
        graph["initializers"][state] = {
            "mode": "map",
            "public_initials": [] if centered else [driver],
            "state_initials": [],
        }
        sources[state] = sorted([driver, state])
        formula["initializers"][state] = "0" if centered else driver
        formula["equations"][state] = f"exp({rate})*({drive}-{state})"
        child["evidence"].setdefault("memory_drivers", {})[state] = driver
        terms.append((state, state))
    for i, (_, term) in enumerate(terms):
        gain = prefix + f"Gain{i}"
        free.append(gain)
        formula["equations"][equation] += f"+{gain}*{term}"
    sources[equation] = sorted(set(sources[equation]) | {n for n, _ in terms})
    formula["parameters"].update(dict.fromkeys(free, 0.0))
    child["formula"] = solver.validate_formula(graph, formula)
    child["revision"] = {"driver": driver, "target": target, "form": form, "free": free}
    if centered:
        child["revision"].update(equation=equation, baseline=finding["baseline"])
    return child


def fit_edit(child: dict, parent: dict, pairs: list[dict], train: list[dict]) -> dict:
    """Optimize only the added coefficients on the observed paired differences."""
    target = child["revision"]["target"]
    free = child["revision"]["free"]
    graph, formula = child["graph"], child["formula"]
    rows = solver._rows(train, "train")
    by_id = {r.trajectory_id: r for r in rows}
    names = sorted(parent["scales"])
    index = names.index(target)
    solver_model = solver._Rollout(graph, formula, names, 4)
    pars = dict(parent["parameters"])
    cases = []
    records = {}
    for pair in pairs:
        a, b = by_id[pair["off"]], by_id[pair["on"]]
        start = pair["start"]
        truth = np.subtract(b.targets[target], a.targets[target])[start:]
        for r in (a, b):
            if r.trajectory_id not in records:
                records[r.trajectory_id] = solver_model.record(r)
        cases.append((a.trajectory_id, b.trajectory_id, start, truth))
    t = np.asarray([r.time for r in rows])
    dt = float(np.max(np.diff(t, axis=1)))
    span = float(np.median(t[:, -1] - t[:, 0]))
    x0 = np.zeros(len(free))
    low, high = np.full_like(x0, -np.inf), np.full_like(x0, np.inf)
    if child["revision"]["form"] != "direct":
        low[0], high[0] = -np.log(span), -np.log(dt)
        x0[0] = (low[0] + high[0]) / 2
    best = None
    calls = 0

    def residual(x):
        nonlocal calls, best
        if calls >= POLICY["gain_calls"]:
            raise TimeoutError("gain budget")
        calls += 1
        values = pars | dict(zip(free, x.tolist(), strict=True))
        params = [values[k] for k in solver_model.parameters]
        errors = []
        try:
            forecasts = dict(
                zip(
                    records,
                    solver_model.run(list(records.values()), params),
                    strict=True,
                )
            )
            for left, right, start, truth in cases:
                (a, _), (b, _) = forecasts[left], forecasts[right]
                pred = (b[index] - a[index])[start:]
                errors.append((pred - truth) / len(truth) ** 0.5)
        except ArithmeticError:
            return np.full(sum(len(c[-1]) for c in cases), 1e12)
        vector = np.concatenate(errors)
        loss = float(vector @ vector)
        if best is None or loss < best[0]:
            best = (loss, values)
        return vector

    with contextlib.suppress(TimeoutError):
        least_squares(residual, x0, bounds=(low, high), x_scale="jac")
    if best is None:
        return {"status": "failed", "evaluations": calls}
    params = best[1]
    effective = solver._effective_sources(graph, formula, params)
    return {
        "status": "fitted",
        "parameters": params,
        "scales": parent["scales"],
        "evaluations": calls,
        "effective_sources": effective,
        "formula_sha256": content_hash(formula),
        "graph_sha256": content_hash(graph),
    }


def validate_edit(
    contract: dict,
    child: dict,
    fit: dict,
    finding: dict,
    parent: dict,
    train: list[dict],
) -> dict:
    """Check model responses, nesting, and preservation of the original forecasts."""
    audit = checks.training_checks(contract, child, fit, train)
    if audit["reasons"]:
        return audit
    driver, target = finding["driver"], finding["target"]
    used = audit["features"]["external_inputs_by_target"]
    reasons = audit["reasons"]
    if (
        set(contract["required_inputs"]).difference(*used.values())
        or driver not in used[target]
    ):
        reasons.append("missing effective external input")
    scales = fit["scales"]
    curves = checks.replay(child, fit, train, "train", contract)["curves"]
    report = contrasts(finding["pairs"], curves, scales)
    audit["targets"] = report
    if not adequate(report[target], scales[target]):
        reasons.append("insufficient contrast recovery")
    if report[target]["error_sd"] >= finding["targets"][target]["error_sd"]:
        reasons.append("contrast did not improve")
    # Replay with only the edited input removed. For a truly omitted input,
    # on all events this must return the original forecast, including changes
    # transmitted through the supplied auxiliary histories.
    baseline = finding.get("baseline", 0.0)
    off = [
        r | {"inputs": r["inputs"] | {driver: [baseline] * len(r["time"])}}
        for r in train
    ]
    counter = checks.replay(child, fit, off, "train", contract)
    if counter["reasons"]:
        reasons.append("counterfactual replay failed")
        return audit
    stats = {}
    for row, base, revised, zero in zip(
        train, parent["curves"], curves, counter["curves"], strict=True
    ):
        name = row["trajectory_id"]
        if any(r["trajectory_id"] != name for r in (base, revised, zero)):
            raise ValueError("Mismatched replay")
        before = checks.error([base], scales)[0]
        after = checks.error([revised], scales)[0]
        nesting = max(
            float(np.max(abs(np.subtract(base["predicted"][k], zero["predicted"][k]))))
            / sd
            for k, sd in scales.items()
        )
        stats[name] = {
            "before": before,
            "after": after,
            "ablation_error_sd": nesting,
            "active": any(x != baseline for x in row["inputs"][driver]),
            "effect": float(
                np.max(
                    abs(
                        np.subtract(
                            revised["predicted"][target], zero["predicted"][target]
                        )
                    )
                )
            ),
        }
        if nesting > 1e-10:
            reasons.append(f"{name} failed neutral-input identity")
        if after > POLICY["event_loss_factor"] * before + 1e-12:
            reasons.append(f"{name} forecast worsened")
    audit["preservation"] = stats
    if any(
        stats[p["on"]]["effect"] <= POLICY["signal_floor_sd"] * scales[target]
        for p in finding["pairs"]
    ):
        reasons.append("unresolved input response")
    return audit
