"""Training-only comparisons of paired input schedules for fitting and revision.

The contrasts describe differences across complete events. Measured auxiliary
channels may also change, so even a good contrast cannot certify a causal path.
"""

import math

import numpy as np

from autoformalism.research import common_input_revision
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research.fitting_input_support import _coverage
from autoformalism.research.trajectory_function_fitting import _rows
from autoformalism.staged_topology import content_hash


def _checked_replay(rows: list, curves: list[dict], scales: dict) -> list[dict]:
    """Bind each replay to its training observations before differencing."""
    by_id = {c["trajectory_id"]: c for c in curves}
    if len(by_id) != len(curves) or by_id.keys() != {r.trajectory_id for r in rows}:
        raise ValueError("Expected one replay per training event")
    checked = []
    for row in rows:
        c = by_id[row.trajectory_id]
        if (
            not np.array_equal(c["time"], row.time)
            or c["observed"].keys() != scales.keys()
            or c["predicted"].keys() != scales.keys()
        ):
            raise ValueError("Replay layout differs from training")
        forecasts = {}
        for name in scales:
            y = np.asarray(c["predicted"][name])
            if (
                not np.array_equal(c["observed"][name], row.targets[name])
                or y.shape != (len(row.time),)
                or y.dtype.kind not in "fiu"
                or not np.isfinite(y).all()
            ):
                raise ValueError("Invalid training observations or forecasts")
            forecasts[name] = y.astype(float, copy=False)
        checked.append(
            c | {"time": row.time, "observed": row.targets, "predicted": forecasts}
        )
    return checked


def _record(driver: str, target: str, pair: dict, sd: float, mandatory: bool) -> dict:
    """Keep the sign at the observed extremum separate from response accuracy."""
    pred, obs = pair["predicted"], pair["observed"]
    if pair["rms"] <= edits.POLICY["signal_floor_sd"] * sd:
        direction = "insufficient_signal"
    elif pred == 0:
        direction = "zero"
    elif (pred > 0) != (obs > 0):
        direction = "wrong_sign"
    else:
        direction = "correct"
    return {
        **pair,
        "driver": driver,
        "target": target,
        "mandatory": mandatory,
        "direction": direction,
        "informative": direction != "insufficient_signal",
        "sign_ok": direction == "correct",
        "adequate": edits.adequate({"pairs": [pair]}, sd),
        "error_sd": pair["rmse"] / sd,
    }


def scope(contract: dict, train: list[dict], scales: dict) -> str:
    """Bind contrast evidence to the exact schedules, observations and policy."""
    return content_hash(
        [
            sorted(train, key=lambda r: r["trajectory_id"]),
            sorted(set(contract.get("required_inputs", []))),
            scales,
            edits.POLICY,
        ]
    )


def opportunities(contract: dict, rows: list[dict]) -> dict:
    """Apply only the necessary schedule conditions of fit_contrasts.assess."""
    train = _rows(rows, "train")
    required = set(contract.get("required_inputs", []))
    if not required <= train[0].inputs.keys():
        raise ValueError("Unknown required input")
    evidence, blockers = {}, {}
    for driver in sorted(required):
        info = _coverage({r.trajectory_id: r.inputs[driver] for r in train})
        status = info["status"]
        evidence[driver] = {"support": status, "rare_ids": info["rare_ids"]}
        if status in ("unexcited", "constant"):
            blockers[driver] = status
        elif status == "single_event":
            pairs = common_input_revision.schedule_pairs(rows, driver)
            evidence[driver]["schedule_pairs"] = pairs
            if not pairs:
                blockers[driver] = "no_match"
    return {"inputs": evidence, "blockers": blockers}


def assess(contract: dict, train: list[dict], curves: list[dict], scales: dict) -> dict:
    """Screen required rare responses and record all comparable training pairs."""
    rows = _rows(train, "train")
    required = set(contract.get("required_inputs", []))
    drivers = set(contract["external_inputs"])
    if (
        drivers != rows[0].inputs.keys()
        or not required <= drivers
        or set(contract["targets"]) != rows[0].targets.keys()
        or scales.keys() != rows[0].targets.keys()
        or any(not math.isfinite(s) or s <= 0 for s in scales.values())
    ):
        raise ValueError("Invalid training contract or scales")
    curves = _checked_replay(rows, curves, scales)
    scales = {k: float(s) for k, s in scales.items()}
    inputs, records, failures, unresolved = {}, [], [], []
    for driver in sorted(drivers):
        coverage = _coverage({r.trajectory_id: r.inputs[driver] for r in rows})
        support = coverage["status"]
        mandatory = driver in required and support == "single_event"
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            pairs = common_input_revision.schedule_pairs(train, driver)
            measures = edits.contrasts(pairs, curves, scales)
        # Same comparison as common_admission.qualify, chosen by observations only.
        best = min(measures, key=lambda n: (-measures[n]["signal_sd"], n), default=None)
        for name, entry in measures.items():
            records.extend(
                _record(driver, name, p, scales[name], mandatory and best == name)
                for p in entry["pairs"]
            )
        if support in {"unexcited", "constant"}:
            status = support
        elif best is None:
            status = "no_match"
        elif any(
            p["rms"] <= edits.POLICY["signal_floor_sd"] * scales[best]
            for p in measures[best]["pairs"]
        ):
            status = "insufficient_signal"
        else:
            status = (
                "adequate"
                if edits.adequate(measures[best], scales[best])
                else "mismatch"
            )
        if mandatory and status != "adequate":
            failures.append(driver)
        if (driver in required and status in {"unexcited", "constant"}) or (
            mandatory and status in {"no_match", "insufficient_signal"}
        ):
            unresolved.append(driver)
        inputs[driver] = {
            **coverage,
            "support": support,
            "status": status,
            "required": driver in required,
            "comparison_target": best,
        }
    mismatches = (
        p for p in records if p["mandatory"] and p["informative"] and not p["adequate"]
    )
    return {
        "scope": scope(contract, train, scales),
        "causal_attribution": False,
        "inputs": inputs,
        "pairs": records,
        "failures": failures,
        "unresolved": unresolved,
        "strongest_rare_mismatch": max(
            mismatches, key=lambda p: p["error_sd"], default=None
        ),
    }


def regressions(parent: dict, trial: dict) -> list[dict]:
    """Protect correct signs and accurate contrasts even on secondary targets."""
    if parent["scope"] != trial["scope"]:
        raise ValueError("Incomparable training contrast scopes")
    lost = []
    for old, new in zip(parent["pairs"], trial["pairs"], strict=True):
        if any(old[k] != new[k] for k in ("driver", "target", "off", "on", "start")):
            raise ValueError("Incomparable training pairs")
        sign = old["sign_ok"] and not new["sign_ok"]
        accuracy = old["adequate"] and not new["adequate"]
        if sign or accuracy:
            lost.append(new | {"lost_sign": sign, "lost_adequacy": accuracy})
    return lost
