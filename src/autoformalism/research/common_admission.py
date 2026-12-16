"""Separate prompt compliance, empirical evidence and choice of revisions."""

from __future__ import annotations

import numpy as np

from autoformalism.research import common_balance, common_input_revision, isolated_store
from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.public_freeze_policy import _ancestors


def replay(spec: dict, fit: dict, rows: list[dict], split: str, contract: dict) -> dict:
    """Apply the typed storage check even when all public symbols are renamed."""
    if split not in {"train", "val"}:
        raise ValueError("Expected development events")
    if contract.get("mode") == "isolated":
        result = checks.replay(spec, fit, rows, split, contract)
        result["reasons"].extend(
            isolated_store.checks(contract, spec, fit, rows, split)
        )
        return result
    if not contract.get("balance"):
        return checks.replay(spec, fit, rows, split, contract)
    result = checks.replay(spec | {"evidence": {}}, fit, rows, split, contract)
    physical = common_balance.checks(
        contract,
        rows,
        spec | {"formula": spec["formula"] | {"parameters": fit["parameters"]}},
        split=split,
        substeps=fit.get("rk4_substeps", 2),
    )
    result["features"]["balance"] = physical
    result["reasons"].extend(physical["reasons"])
    return result


def assess(contract: dict, spec: dict, fit: dict, rows: list[dict]) -> dict:
    """A missing route may be repaired only after other checks have passed."""
    if fit["status"] != "fitted":
        return {"reasons": [fit["status"]], "nmse": None}
    if not contract.get("balance") and contract.get("mode") != "isolated":
        return checks.training_checks(contract, spec, fit, rows)
    audit = replay(spec, fit, rows, "train", contract)
    audit.pop("curves")
    if audit["nmse"] is None or audit["nmse"] > checks.MEAN_LIMIT:
        audit["reasons"].append("training mean error above limit")
    return audit


def _response(spec: dict, fit: dict, rows: list[dict], source: str) -> dict:
    """Measure model sensitivity holding every other supplied trajectory fixed.

    Compare changes at two resolutions. A literal occurrence, a gain that
    cancels, or a response smaller than the resolution gap does not suffice.
    """
    parsed = solver._rows(rows, "train")
    clamped = solver._rows(
        [
            r
            | {
                "inputs": r["inputs"]
                | {source: [r["inputs"][source][0]] * len(r["time"])}
            }
            for r in rows
        ],
        "train",
    )
    names = sorted(fit["scales"])
    changes = []
    for steps in solver.replay_grid(fit.get("rk4_substeps", 2)):
        model = solver._Rollout(spec["graph"], spec["formula"], names, steps)
        params = [fit["parameters"][k] for k in model.parameters]

        def run(events, model=model, params=params):
            return np.concatenate(
                [y for y, _ in model.run([model.record(r) for r in events], params)],
                axis=1,
            )

        try:
            changes.append(run(parsed) - run(clamped))
        except ArithmeticError:
            return {"passed": False, "reason": "clamped rollout unreliable"}
    results = {}
    for i, name in enumerate(names):
        amp = float(np.max(abs(changes[1][i])))
        gap = float(np.max(abs(changes[0][i] - changes[1][i])))
        results[name] = {
            "peak_change": amp,
            "grid_gap": gap,
            "resolved": amp
            > max(gap, edits.POLICY["signal_floor_sd"] * fit["scales"][name]),
        }
    return {"passed": any(r["resolved"] for r in results.values()), "targets": results}


def qualify(
    contract: dict, spec: dict, fit: dict, rows: list[dict], before: dict
) -> dict:
    """Check every required external route and any isolated rare schedule."""
    edges = fit["effective_sources"]
    support = common_input_revision.inventory(spec, rows)
    targets = {n: _ancestors(n, edges)[1] for n in contract["targets"]}
    reports = {}
    reasons = []
    for name in sorted(contract["required_inputs"]):
        reached = sorted(n for n, drivers in targets.items() if name in drivers)
        status = support["inputs"][name]["status"]
        report = {"reached": reached, "support": status}
        reports[name] = report
        if not reached:
            reasons.append(f"{name} has no fitted route")
            continue
        response = _response(spec, fit, rows, name)
        report["sensitivity"] = response
        if not response["passed"]:
            reasons.append(f"{name} response unresolved")
        if status != "single_event":
            continue
        pairs = common_input_revision.schedule_pairs(rows, name)
        measurements = edits.contrasts(pairs, before["curves"], fit["scales"])
        if not measurements:
            reasons.append(f"{name} has no matched comparison")
            continue
        target = min(measurements, key=lambda k: (-measurements[k]["signal_sd"], k))
        report.update(comparison_target=target, contrast=measurements[target])
        if target not in reached or not edits.adequate(
            measurements[target], fit["scales"][target]
        ):
            reasons.append(f"{name} single-event contrast unresolved")
    return {"reasons": reasons, "inputs": reports}


def finalize(
    spec: dict, fit: dict, contract: dict, rows: list[dict], audit: dict
) -> dict:
    """Apply one identical input gate to intact and revised forecasts."""
    if audit["reasons"]:
        return audit
    before = replay(spec, fit, rows, "train", contract)
    if before["reasons"] or before["nmse"] != audit["nmse"]:
        raise ValueError("Inconsistent training replay")
    verdict = qualify(contract, spec, fit, rows, before)
    return audit | {"input_use": verdict["inputs"], "reasons": verdict["reasons"]}
