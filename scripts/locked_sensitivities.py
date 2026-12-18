"""Read a locked full-training choice and differentiate its independent replay.

This adapter never runs a fit. Diagnostic-only selections stay diagnostic, and
an abstention never falls back to a failed model or an unselected candidate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import feature_refit, fit_information, intervention_guards
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash
from scripts import load_feedback_fit as receipts
from scripts import refit_feedback


def _ordinary(root: Path, row: dict) -> dict:
    """Replay a verified ordinary fit without assuming a protected triplet."""
    label = row["label"]
    name, _ = label.split("/")
    plan, lock = receipts._index(root)
    choice = sealed_read(root / label / "choice.json")
    coverage = sealed_read(root / label / "coverage.json")
    if (
        row["choice_sha256"] != lock["choices"][label]
        or choice["artifact_sha256"] != row["choice_sha256"]
        or coverage["artifact_sha256"] != choice["coverage"]
        or choice["omitted"] != []
        or choice.get("recovered")
    ):
        raise ValueError("Changed ordinary lock")
    folder, decision, _ = receipts._source(root, None, label, plan, choice, coverage)
    model = choice["model"]
    (entry,) = (
        r
        for branch in decision["branches"]
        for r in (branch["parent"], *branch["trials"])
        if r["id"] == model["id"]
    )
    study = receipts.study
    saved = study._parent(folder, entry, model["spec"])
    text, train, actual = study.engine._input(name, [])
    contract = study.engine.prose_reader.incumbent(text, train)[1]
    if (
        coverage["input"] != actual
        or contract != model["contract"]
        or study.audit_joint_coverage.opportunities(contract, train)
        != coverage["screen"]
        or saved["input_sha256"]
        != content_hash([{"required_inputs": [], **contract}, model["spec"], train])
        or saved["fit"] != model["fit"]
        or saved["numerical_agreement"] != row["numerical_agreement"]
    ):
        raise ValueError("Changed ordinary training evidence")
    packet = row | {
        "status": "ready",
        "reason": None,
        "contract": contract,
        "spec": model["spec"],
        "fit": saved["fit"],
        "train": train,
        "seed": saved["seed"],
        "curves": saved["curves"],
    }
    engine = refit_feedback.engine_for(packet)
    replay = engine.replay({"parameters": saved["fit"]["parameters"]})
    if (
        not replay
        or replay[0] != saved["fit"]
        or replay[1]["curves"] != saved["curves"]
        or replay[1]["nmse"] != saved["nmse"]
        or replay[1]["per_target"] != saved["per_target"]
    ):
        raise ValueError("Ordinary fit differs from its locked replay")
    report = receipts.release.fit._describe(engine, *replay)
    report["response_shape"] = receipts.release.response_shape.assess(
        report, saved["curves"]
    )
    return packet | {"report": report}


def load(root: Path, label: str) -> dict:
    """Return the full training packet or a reason to abstain from diagnosis."""
    if "/" not in label:
        label += "/full"
    withheld = {"status": "withheld", "label": label}
    if label.count("/") != 1 or not label.endswith("/full"):
        return withheld | {"reason": "Only full-training locks are supported"}
    try:
        row = receipts.load(root, label)
        if row["omitted"]:
            raise ValueError("Unexpected omitted training events")
        if (
            row["status"] == "unsupported"
            and row["reason"] == "no protected reference pair"
        ):
            row = _ordinary(root, row)
        if row["status"] != "ready":
            return row
        if row["numerical_agreement"] is not True:
            return withheld | {"reason": "Independent fit agreement unconfirmed"}
        return row | {"packet_sha256": content_hash(row)}
    except (
        ArithmeticError,
        AttributeError,
        IndexError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return withheld | {"reason": "Missing or inconsistent training lock or replay"}


def _bounds(engine, packet: dict, keys: list[str], units: np.ndarray) -> tuple:
    """Translate the certified direct response limits to scaled increments."""
    lo, hi = np.full(len(keys), -np.inf), np.full(len(keys), np.inf)
    reference = packet.get("restricted", packet["report"])
    for key, rule in intervention_guards.bounds(engine, reference).items():
        i = keys.index(key)
        value = packet["fit"]["parameters"][key]
        sign = rule["sign"]
        edge = (sign * rule["minimum"] - value) / units[i]
        if not np.isfinite(edge) or sign * edge > 1e-10:
            raise ValueError("Retained point violates its gain limit")
        if sign > 0:
            lo[i] = min(0.0, edge)
        else:
            hi[i] = max(0.0, edge)
    return lo, hi


def extract(
    packet: dict,
    *,
    audit: dict | None = None,
) -> tuple[list[str], np.ndarray, list[str], dict[str, slice], np.ndarray, np.ndarray]:
    """Return free keys, error/tangent tensor, outputs, events and step bounds.

    Column zero is (prediction - observation) / training target scale. The
    following columns differentiate it in units max(0.1, abs(fitted value)).
    The step bounds account for direct gain limits only. All nonlinear guards
    must still be applied to an actual refit. Optional audit records whether a
    nonfinite automatic derivative needed independent differencing.
    """
    if (
        packet.get("status") != "ready"
        or packet.get("omitted") != []
        or packet.get("packet_sha256")
        != content_hash({k: v for k, v in packet.items() if k != "packet_sha256"})
    ):
        raise ValueError("Expected a verified full-training packet")
    e = refit_feedback.engine_for(packet)
    point = e.vector(packet["fit"]["parameters"])
    free = [k for k, take in zip(e.keys, e.free, strict=True) if take]
    if (
        not np.array_equal(point[~e.free], e.start[~e.free])
        or packet["fit"]["scales"] != e.scales
        or [r.trajectory_id for r in e.rows] != packet["events"]
    ):
        raise ValueError("Inconsistent coordinates, scales or event order")
    units = np.maximum(0.1, np.abs(point[e.free]))
    lo, hi = _bounds(e, packet, free, units)
    _, finer = solver.replay_grid(e.substeps)
    model = solver._Rollout(e.graph, e.formula, e.names, finer)
    records = [model.record(r) for r in e.rows]
    errors = np.empty((*e.obs.shape, len(free) + 1))
    derivatives, events = {}, {}
    cursor = 0
    for r, (flow, args), (y, _), curve in zip(
        e.rows, records, model.run(records, point), packet["curves"], strict=True
    ):
        n = len(r.time)
        region = events[r.trajectory_id] = slice(cursor, cursor + n)
        cursor += n
        if (
            r.trajectory_id != curve["trajectory_id"]
            or not np.array_equal(r.time, curve["time"])
            or not np.array_equal(y, [curve["predicted"][k] for k in e.names])
            or not np.array_equal(
                e.obs[:, region], [curve["observed"][k] for k in e.names]
            )
        ):
            raise ValueError("Tangent replay differs from locked curves")
        errors[:, region, 0] = y - e.obs[:, region]
        if free:
            if n not in derivatives:
                derivatives[n] = feature_refit._derivative(flow, model.ca)
            jac = np.asarray(derivatives[n](point, *args))[:, e.free] * units
            errors[:, region, 1:] = jac.reshape(n, len(e.names), len(free)).swapaxes(
                0, 1
            )
    errors /= e.scale[:, None, None]
    invalid = ~np.isfinite(errors[:, :, 1:]).all(axis=(0, 1))
    info = {
        "method": "automatic",
        "nonfinite_columns": [free[i] for i in np.flatnonzero(invalid)],
        "calls": 0,
        "agreement": {},
        "reasons": [],
    }
    if invalid.any():
        # A smooth product may contain a singular factor derivative. Require
        # the existing two-sided, two-step, two-grid checks before substituting
        # any column. Undo the information diagnostic's event weights.
        info["method"] = "checked_finite_difference_fallback"
        columns = fit_information._columns(e, point, np.maximum(0.1, abs(point)), info)
        if info["reasons"] or len(columns) != len(free):
            if audit is not None:
                audit.update(info)
            raise ValueError("Independent derivative agreement failed")
        weights = fit_information.weights(e.rows, e.names, [], [])
        for i in np.flatnonzero(invalid):
            errors[:, :, i + 1] = columns[i] / weights
    if audit is not None:
        audit.update(info)
    if cursor != errors.shape[1] or not np.isfinite(errors).all():
        raise ValueError("Invalid training derivatives")
    return free, errors, e.names, events, lo, hi
