"""Score locked predictions on two synthetic intervention pairs without fitting."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as contrasts
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash


def _pairs(contract: dict, parsed: list) -> list[dict]:
    """Check the audit-only layout and align each intervention to its control."""
    by_id = {r.trajectory_id: r for r in parsed}
    targets = contract["targets"]
    inputs = contract["external_inputs"]
    if (
        set(by_id) != {f"audit_{i:02}_{arm}" for i in range(2) for arm in ("off", "on")}
        or len(targets) != 2
        or len(inputs) != 1
        or set(targets) != parsed[0].targets.keys()
        or set(inputs) != parsed[0].inputs.keys()
        or contract["target_domains"].keys() != set(targets)
        or contract.get("auxiliaries")
        or parsed[0].auxiliaries
        or parsed[0].covariates
    ):
        raise ValueError("Expected two synthetic audit pairs with two measured outputs")
    driver = inputs[0]
    result = []
    for i in range(2):
        on, off = by_id[f"audit_{i:02}_on"], by_id[f"audit_{i:02}_off"]
        changed = np.flatnonzero(on.inputs[driver])
        if (
            not changed.size
            or any(off.inputs[driver])
            or on.time != off.time
            or any(on.targets[t][0] != off.targets[t][0] for t in targets)
        ):
            raise ValueError("Unmatched synthetic audit intervention")
        result.append(
            {
                "on": on.trajectory_id,
                "off": off.trajectory_id,
                "start": int(changed[0]),
            }
        )
    return result


def _responses(pairs: list[dict], curves: list[dict], scales: dict) -> list[dict]:
    """Measure signed-amplitude error at the observed extremum and waveform error."""
    result = []
    for target, report in contrasts.contrasts(pairs, curves, scales).items():
        sd = scales[target]
        for p in report["pairs"]:
            signal = p["rms"] > contrasts.POLICY["signal_floor_sd"] * sd
            peak = abs(p["predicted"] / p["observed"] - 1) if signal else None
            waveform = p["rmse"] / p["rms"] if signal else None
            if signal and not (math.isfinite(peak) and math.isfinite(waveform)):
                raise ArithmeticError("Nonfinite contrast")
            result.append(
                p
                | {
                    "target": target,
                    "informative": signal,
                    "peak": peak,
                    "waveform": waveform,
                    "adequate": contrasts.adequate({"pairs": [p]}, sd),
                }
            )
    return result


def score(contract: dict, rows: list[dict], spec: dict, fit: dict) -> dict:
    """Verify both grids with initial readings only, then score the finer grid."""
    parsed = solver._rows(rows, "audit")
    pairs = _pairs(contract, parsed)
    failed = {"passed": False, "nmse": None, "per_target": {}, "pairs": []}
    if fit.get("status") != "fitted":
        return failed | {"status": "fit_unavailable"}
    scales = fit["scales"]
    if (
        fit["graph_sha256"] != content_hash(spec["graph"])
        or fit["formula_sha256"] != content_hash(spec["formula"])
        or fit["parameters"].keys() != spec["formula"]["parameters"].keys()
        or any(not math.isfinite(v) for v in fit["parameters"].values())
        or scales.keys() != parsed[0].targets.keys()
        or any(not math.isfinite(s) or s <= 0 for s in scales.values())
    ):
        raise ValueError("Incompatible locked fit or training scales")
    solver.replay_grid(fit["rk4_substeps"])
    # No post-initial target value is passed even to the replay diagnostics.
    masked = [
        r.model_dump()
        | {"targets": {k: (y[0],) * len(y) for k, y in r.targets.items()}}
        for r in parsed
    ]
    try:
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            replay = checks.replay(spec, fit, masked, "audit", contract)
            if replay["reasons"]:
                return failed | {
                    "status": "replay_failed",
                    "reasons": replay["reasons"],
                }
            observed = {r.trajectory_id: r.targets for r in parsed}
            curves = [
                c | {"observed": observed[c["trajectory_id"]]} for c in replay["curves"]
            ]
            nmse, per_target = checks.error(curves, scales)
            responses = _responses(pairs, curves, scales)
    except ArithmeticError:
        return failed | {"status": "numerical_failure"}
    return {
        "status": "scored",
        "nmse": nmse,
        "per_target": per_target,
        "grid_gap": replay["features"]["grid_gap"],
        "pairs": responses,
        "passed": len(responses) == 4 and all(p["adequate"] for p in responses),
    }
