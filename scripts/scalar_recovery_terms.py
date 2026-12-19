"""Nested curvature of a shared input drive, with optional causal filtering.

For each varying input, use isolated training responses to express its
excursion in common target units. These associations set a reference direction
only. Every retained gain still needs numerical and pathway checks after fitting.
"""

from __future__ import annotations

from copy import deepcopy
from math import log

import numpy as np

from autoformalism.research import (
    common_construction,
    fitting_input_support,
    integrated_roster,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.public_freeze_policy import _ancestors


def _drive(rows: list, y: str, names: list[str]) -> dict:
    """Normalize by median within-event response per unit isolated excursion."""
    levels = {k: float(np.median([r.inputs[k][0] for r in rows])) for k in names}
    ratios = {k: [] for k in names}
    span = max(float(np.ptp(r.targets[y])) for r in rows)
    if not 1e-10 < span < 1e12:
        return {}
    for r in rows:
        varied = [k for k, v in r.inputs.items() if min(v) < max(v)]
        if len(varied) != 1 or varied[0] not in ratios:
            continue
        k = varied[0]
        u = np.asarray(r.inputs[k]) - r.inputs[k][0]
        change = (np.asarray(r.targets[y]) - r.targets[y][0]) / span
        if np.max(abs(u)) > 1e-10:
            ratios[k].append(float((u @ change) / (u @ u)))
    return {
        k: (levels[k], weight)
        for k, v in ratios.items()
        if v and 1e-10 < abs(weight := float(np.median(v))) < 1e12
    }


def _extend(
    spec: dict, y: str, drive: dict, rate: float, kind: str, taken: set
) -> dict:
    """Add signed gains with exact parent recovery when the gains vanish."""
    child = deepcopy(spec)
    g, f = child["graph"], child["formula"]
    params = f["parameters"]
    prefix = "response"
    while any(n.startswith(prefix) for n in taken):
        prefix += "Z"
    source = "+".join(f"({w})*({k}-({center}))" for k, (center, w) in drive.items())
    current = f"({source})"
    memory = prefix + "Lag"
    if kind != "direct":
        speed = prefix + "Rate"
        params[speed] = rate
        g["variable_types"][memory] = "differential"
        g["sources"][memory] = sorted([memory, *drive])
        g["initializers"][memory] = {"mode": "value", "scope": "shared_training"}
        f["initializers"][memory] = "0"
        f["equations"][memory] = f"exp({speed})*({current}-{memory})"
    sources = set(g["sources"][y])
    if kind != "delayed":
        sources.update(drive)
    if kind != "direct":
        sources.add(memory)
    g["sources"][y] = sorted(sources)

    # Distinguish the saturating even response and its signed asymmetry.
    def curvature(x):
        return [f"tanh({x})**2", f"tanh({x})**3"]

    terms = curvature(current if kind == "direct" else memory)
    if kind == "transient":
        terms.append(f"tanh({memory})*tanh({current}-{memory})")
    if kind == "combined":
        terms.extend(curvature(current))
    for j, term in enumerate(terms):
        gain = f"{prefix}Gain{j}"
        params[gain] = 0.0
        f["equations"][y] = f"({f['equations'][y]})+{gain}*({term})"
    child["formula"] = solver.validate_formula(g, f)
    child["evidence"]["shared_drive"] = {
        "target": y,
        "kind": kind,
        "center_and_weight": {k: list(v) for k, v in drive.items()},
        "memory": None if kind == "direct" else memory,
        "estimator": "median normalized response slope on isolated fitting events",
    }
    child.pop("initial_nmse", None)
    return child


def alternatives(
    contract: dict, spec: dict, train: list[dict]
) -> list[tuple[str, dict]]:
    """Offer at most four common-drive terms for one unconstrained balance."""
    rows = sorted(solver._rows(train, "train"), key=lambda r: r.trajectory_id)
    g = spec["graph"]
    solver.validate_formula(g, spec["formula"])
    if (
        len(contract["targets"]) != 1
        or contract.get("balance")
        or contract.get("mode") in ("transfer", "isolated")
        or contract.get("removal")
        or spec["evidence"].get("transfer")
        or "shared_drive" in spec["evidence"]
    ):
        return []
    (y,) = contract["targets"]
    if g["variable_types"].get(y) != "differential":
        return []
    protected = {
        r["driver"] for r in contract.get("directions", []) if r.get("expected_sign")
    }
    names = sorted(
        (_ancestors(y, g["sources"])[1] & set(contract["external_inputs"])) - protected
    )
    drive = _drive(rows, y, names)
    if len(drive) < 2:
        return []
    dt = np.max([max(np.diff(r.time)) for r in rows])
    duration = np.median([r.time[-1] - r.time[0] for r in rows])
    rate = -log(dt * max(1, duration / dt) ** 0.25)
    taken = (
        set(g["variable_types"])
        | set(spec["formula"]["parameters"])
        | set(rows[0].inputs)
        | set(rows[0].auxiliaries)
        | set(rows[0].covariates)
    )
    proposals = []
    for kind in ("direct", "delayed", "transient", "combined"):
        child = _extend(spec, y, drive, rate, kind, taken)
        if (
            integrated_roster.forbidden_uses(contract, child)
            or common_construction.preflight(contract, child, train)["reasons"]
        ):
            continue
        support = fitting_input_support.analyze_support(contract, child, train)
        if not support["missing_inputs"] and not support["missing"]:
            proposals.append(("shared-" + kind, child))
    return proposals
