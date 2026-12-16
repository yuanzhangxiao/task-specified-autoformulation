"""Training error forced by the CSTR-hard handoff's shared linear responses."""

from __future__ import annotations

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver


def _laws(split: bool, memory: bool) -> dict[str, str]:
    """Only these state-linear laws have been audited for this comparison."""
    laws = {
        "T": (
            "pb+-exp(pr)*(T-(365.44379525446493))+pb0*(Cf-(1.0))"
            "+pb1*(Tf-(350.0))+pb2*(Tjf-(330.0))+pz0"
        ),
        "pz0": "pg0*(Cf-(1.0))-exp(pr0)*pz0",
    }
    if split:
        laws["T"] += "+pz1"
        laws["pz1"] = "pg1*(Tjf-(330.0))-exp(pr1)*pz1"
    else:
        laws["pz0"] += "+pg1*(Tjf-(330.0))"
    laws["T"] += "+pq*(Tjf-(330.0))*(Tjf-(330.0))"
    if memory:
        laws["T"] += "+revisionGain0*revisionZ"
        laws["revisionZ"] = "exp(revisionLogRate)*((T-(365.13129525446493))-revisionZ)"
    return laws


def _check_models(data: dict) -> None:
    """Enforce identical preparation for the matched events in all three arms."""
    split = "pz1" in data["parent_spec"]["graph"]["variable_types"]
    for arm in ("parent", "control", "child"):
        spec = data[arm + "_spec"]
        graph = spec["graph"]
        formula = solver.validate_formula(graph, spec["formula"])
        laws = _laws(split, arm == "child")
        initials = {"pz0": "pc0"}
        if split:
            initials["pz1"] = "pc1"
        rules = {n: {"mode": "value", "scope": "shared_training"} for n in initials}
        rules["T"] = {"mode": "observed_initial", "channel": "T"}
        if arm == "child":
            initials["revisionZ"] = "0"
            rules["revisionZ"] = {
                "mode": "map",
                "public_initials": [],
                "state_initials": [],
            }
        if (
            graph["variable_types"] != dict.fromkeys(laws, "differential")
            or graph["initializers"] != rules
            or formula["equations"] != laws
            or formula["initializers"] != initials
        ):
            raise ValueError("Unsupported CSTR temperature equations or preparation")


def bound(data: dict) -> dict:
    """Project observations onto the four forbidden directions at each sample.

    Each matched pulse shares the same shape. Thus the event vector of predicted
    T at any time is in the span of 1, Cf, Tf, Tjf and Tjf² pulse amplitudes.
    The squared signal can have a different temporal shape. Both continuous
    evolution and common-grid RK4 preserve this span, including T feedback.
    The orthogonal residual gives a lower bound even if all other events fit
    perfectly. Like discovery_checks.error, exclude t=0 and average over events.
    """
    _check_models(data)
    rows = solver._rows(data["train"], "train")
    by_id = {r.trajectory_id: r for r in rows}
    channels = ("Cf", "Tf", "Tjf")
    if (
        data["contract"]["targets"] != ["T"]
        or set(rows[0].targets) != {"T"}
        or set(rows[0].inputs) != set(channels)
        or set(by_id) != {f"train_{i:03d}" for i in range(16)}
        or any(not np.array_equal(r.time, rows[0].time) for r in rows)
    ):
        raise ValueError("Expected the aligned CSTR-hard training schedules")
    events = [f"train_{i:03d}" for i in (0, 1, 2, 5, 6, 9, 10, 13, 14)]
    y = np.array([by_id[k].targets["T"] for k in events])
    u = np.array([[by_id[k].inputs[n] for n in channels] for k in events])
    pulse = u[1, 0] != 1.0
    if not pulse.any() or pulse[0] or not np.all(y[:, 0] == y[0, 0]):
        raise ValueError("Expected a shared initial T and a nonempty pulse")
    center = np.array([1.0, 350.0, 330.0])
    levels = u[:, :, np.argmax(pulse)]
    if not np.array_equal(u, np.where(pulse, levels[:, :, None], center[:, None])):
        raise ValueError("Mismatched CSTR pulse schedules")
    cf, tf, jacket = (levels - center).T
    design = np.column_stack([np.ones(len(events)), cf, tf, jacket, jacket**2])
    # The five independent events determine every other event in the block.
    basis, rest = [0, 1, 3, 5, 6], [2, 4, 7, 8]
    if np.linalg.matrix_rank(design[basis]) != len(basis):
        raise ValueError("Degenerate CSTR pulse amplitudes")
    identities = np.eye(len(events))[rest]
    identities[:, basis] = -np.linalg.solve(design[basis].T, design[rest].T).T
    q, _ = np.linalg.qr(identities.T)
    sd = max(float(np.std([r.targets["T"] for r in rows])), 1e-8)
    if any(
        not np.isclose(data[k]["fit"]["scales"]["T"], sd, rtol=1e-12, atol=0)
        for k in ("parent", "control", "child")
    ):
        raise ValueError("Expected the common pooled training scale")
    post = y[:, 1:] - y[0, 1:]
    return {
        "training_only": True,
        "training_nmse_lower_bound": float(
            np.mean(np.sum((q.T @ post / sd) ** 2, axis=0)) / len(rows)
        ),
        "events": events,
        "identities": [
            {
                "coefficients": {
                    k: float(v) for k, v in zip(events, row, strict=True) if v
                },
                "observed_rms_K": float(np.sqrt(np.mean((row @ post) ** 2))),
            }
            for row in identities
        ],
        "scope": (
            "A floor above roundoff rules out exact fitting with shared coefficients. "
            "It does not establish incompatibility of event caps or nominated points."
        ),
    }
