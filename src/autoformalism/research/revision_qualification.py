"""Use only fitting rows to qualify revision endpoints and decide preservation."""

from __future__ import annotations

import numpy as np

from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_revision_metrics as metrics
from autoformalism.research.revision_search import ResponseObjective
from autoformalism.research.staged_fitting import _settled
from autoformalism.staged_topology import content_hash


def _endpoint(obj: ResponseObjective, point: dict, protect: bool) -> dict:
    """Independently replay the unprojected expression at restored parameters."""
    e = obj.engine
    p = point["parameters"]
    entry = {"fit": None, "reasons": [], "loss": None}
    checked = e.replay(point)
    if checked is None:
        return entry | {"reasons": point["replay_reasons"]}
    fit, replay = checked
    audit = checks.training_checks(e.contract, e.spec, fit, e.train)
    reasons = list(audit["reasons"])
    inputs = audit["features"]["external_inputs_by_target"]
    missing = set(e.contract["required_inputs"]).difference(*inputs.values())
    reasons.extend(f"unused forcing {k}" for k in sorted(missing))
    if not obj.allowed_rate(p):
        reasons.append("filter timescale out of range")
    return {
        "fit": fit,
        "reasons": reasons,
        "audit": audit,
        "loss": obj.loss(replay["curves"], protect),
    }


def _arm(obj, item, policy, runs, reference):
    """Select feasible replayed checkpoints by each arm's own fitting objective."""
    e = obj.engine
    protect = policy == "protected"
    points = {}
    attempts = []
    candidates = []
    if policy == "start":
        runs = [[{"parameters": e.formula["parameters"]}]]
    for idx, shots in enumerate(runs):
        options = []
        for stage, point in enumerate(shots):
            if point["parameters"] is None:
                continue
            token = content_hash(point["parameters"])
            if token not in points:
                points[token] = _endpoint(obj, point.copy(), protect)
            a = points[token]
            if a["fit"]:
                options.append((bool(a["reasons"]), a["loss"], idx, stage, token))
        best = min(options) if options else None
        if best is not None:
            candidates.append(best)
        if policy == "start":
            continue
        last = shots[-1]
        stop = last.get("terminal")
        attempt = {
            "stop": last["stop"],
            "calls": sum(s["calls"] for s in shots),
            "terminal_matches": False,
            "terminal_exists": bool(stop),
            "terminal_reasons": stop["replay_reasons"] if stop else [],
            "terminal_nmse": stop.get("training_nmse") if stop else None,
            "retained_stage": best[3] if best else None,
            "eligible": False,
        }
        if best is not None:
            endpoint = points[best[-1]]
            attempt["eligible"] = not endpoint["reasons"]
            attempt["training_nmse"] = endpoint["audit"]["nmse"]
            if stop and not stop["replay_reasons"]:
                x = e.vector(endpoint["fit"]["parameters"])
                t = e.vector(stop["parameters"])
                gap = np.max(abs(t - x) / np.maximum(abs(x), e.units))
                attempt.update(
                    parameter_gap=float(gap),
                    terminal_matches=bool(
                        gap <= 1e-6 and obj.allowed_rate(stop["parameters"])
                    ),
                )
        attempts.append(attempt)
    arm = {
        "attempts": attempts,
        "calls": sum(a["calls"] for a in attempts),
        "passed": False,
        "reliable": False,
        "eligible": False,
        "metrics": None,
        "fit": None,
    }
    if not candidates:
        failures = {r for a in points.values() for r in a["reasons"]}
        return arm | {"reasons": sorted(failures) or ["no sampled-feasible checkpoint"]}
    _, _, idx, stage, token = min(candidates)
    winner = points[token]
    report = metrics.measure(
        e.contract,
        e.spec,
        winner["fit"]["parameters"],
        e.train,
        item,
        reference,
        substeps=e.substeps,
    )
    reasons = list(winner["reasons"])
    if not report["effective"]:
        reasons.append("missing effective input at intended target")
    if not report["resolved"]:
        reasons.append("unresolved conditional response")
    if report["reasons"]:
        reasons.extend(report["reasons"])
    eligible = not reasons
    steady = (
        eligible
        and len(attempts) == 2
        and all(a["eligible"] for a in attempts)
        and _settled(arm)
    )
    return (
        arm
        | winner
        | {
            "reasons": reasons,
            "start_index": idx,
            "stage": stage,
            "metrics": report,
            "eligible": eligible,
            "passed": eligible and report["adequate"],
            "reliable": steady,
        }
    )


def select(arms: dict) -> str | None:
    """Provisional within-model choice. A calibrated incumbent has extra safeguards."""
    valid = []
    for key, arm in arms.items():
        if not arm["passed"]:
            continue
        m = arm["metrics"]
        if "start" in arms and key != "start":
            ref = m["reference"]
            if (
                not ref
                or ref["reasons"]
                or not ref["improved"]
                or ref["event_regressions"] != []
            ):
                continue
        valid.append((m["nmse"], key))
    return min(valid)[1] if valid else None


def qualify(
    obj: ResponseObjective, item: dict, saved: dict, reference: dict | None
) -> dict:
    """Parent diagnostics are separate from the search and from cold selection."""
    e = obj.engine
    if (
        saved["fit_data_sha256"] != content_hash(e.train)
        or saved["fit_ids"] != [row.trajectory_id for row in e.rows]
        or saved["coordinates"] != e.keys
    ):
        raise ValueError("Search does not match fitting subset")
    arms = {
        policy: _arm(obj, item, policy, attempts, reference)
        for policy, attempts in saved["policies"].items()
    }
    if item["start"] == "warm":
        arms["start"] = _arm(obj, item, "start", [], reference)
    result = {
        k: item[k]
        for k in (
            "id",
            "start",
            "task",
            "panel",
            "parent_id",
            "form",
            "driver",
            "target",
        )
    }
    return result | {
        "fit_ids": saved["fit_ids"],
        "arms": arms,
        "selected": select(arms),
    }
