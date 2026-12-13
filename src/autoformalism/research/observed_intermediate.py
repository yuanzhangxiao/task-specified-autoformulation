"""Test whether an omitted forcing acts through a measured intermediate.

A fitted dependence on a supplied trace is conditional on that trace. To claim
a generated route we replace every ongoing use of it with a simulated state.
The interval regression can observe training targets. The coupled forecast
only gets their permitted initial observations.
"""

from __future__ import annotations

import re
from copy import deepcopy

import numpy as np

from autoformalism.research import common_admission as gates
from autoformalism.research import common_construction as construction
from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.staged_topology import content_hash


def _regress(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    norm = np.linalg.norm(x, axis=0)
    if min(norm) == 0:
        return None
    beta, _, rank, _ = np.linalg.lstsq(x / norm, y, rcond=1e-9)
    return beta / norm if rank == x.shape[1] else None


def _projection(
    rows: list[dict], driver: str, aux: str, feedback: str | None, differences: bool
) -> dict:
    """Predict measured increments on each excluded training event.

    The competing regression without the driver is allowed an intercept,
    self feedback and the same optional target, even for a difference law.
    """
    parts = []
    for row in rows:
        values = row["inputs"] | row["targets"] | row["auxiliaries"]
        dt = np.diff(row["time"])

        def integral(name, values=values, dt=dt):
            y = np.asarray(values[name])
            return dt * (y[1:] + y[:-1]) / 2

        z = integral(aux)
        forcing = integral(driver)
        other = [integral(feedback)] if feedback else []
        null = np.column_stack([dt, z, *other])
        x = np.column_stack(
            [a - z for a in [forcing, *other]]
            if differences
            else [forcing, dt, z, *other]
        )
        parts.append((x, null, np.diff(values[aux])))
    matrix, null, y = (np.concatenate(items) for items in zip(*parts, strict=True))
    beta = _regress(matrix, y)
    if beta is None:
        return {"reason": "dependent regressors"}
    losses = []
    start = 0
    for x, reduced, actual in parts:
        end = start + len(actual)
        train = np.ones(len(y), dtype=bool)
        train[start:end] = False
        start = end
        full = _regress(matrix[train], y[train])
        if full is None:
            return {"reason": "insufficient variation when an event is omitted"}
        small = np.linalg.lstsq(null[train], y[train], rcond=1e-12)[0]
        losses.append(
            [
                float(np.mean((design @ b - actual) ** 2))
                for design, b in ((x, full), (reduced, small))
            ]
        )
    complete, without = np.mean(losses, axis=0).tolist()
    result = {
        "increment_mse": complete,
        "without_driver_mse": without,
        "coefficients": beta.tolist(),
        "event_count": len(parts),
    }
    if complete >= without:
        result["reason"] = "input does not improve withheld increment prediction"
    return result


def _substitute(parent: dict, info: dict, reserved: set[str]) -> dict:
    """Retain the original initial-value maps, including any time-zero readings."""
    child = deepcopy(parent)
    graph, formula = child["graph"], child["formula"]
    aux, driver, other = info["observed"], info["driver"], info["feedback"]
    existing = reserved | set(graph["sources"]) | set(formula["parameters"])
    prefix = "proxy"
    while any(name.startswith(prefix) for name in existing):
        prefix += "x"
    z = prefix + "State"
    for key, names in graph["sources"].items():
        if aux in names:
            graph["sources"][key] = sorted(z if n == aux else n for n in names)
            formula["equations"][key] = re.sub(
                rf"\b{re.escape(aux)}\b", z, formula["equations"][key]
            )
    extras = [other] if other else []
    features = (
        [f"({n}-{z})" for n in (driver, *extras)]
        if info["differences"]
        else [driver, "1", z, *extras]
    )
    gains = [prefix + str(i) for i in range(len(features))]
    graph["variable_types"][z] = "differential"
    graph["sources"][z] = sorted([driver, z, *extras])
    graph["initializers"][z] = {"mode": "observed_initial", "channel": aux}
    formula["equations"][z] = "+".join(
        f"{g}*{f}" for g, f in zip(gains, features, strict=True)
    )
    formula["parameters"].update(zip(gains, info["coefficients"], strict=True))
    child["formula"] = solver.validate_formula(graph, formula)
    child["revision"] = info | {
        "form": "observed_intermediate",
        "state": z,
        "free": gains,
    }
    child["family"] += "+intermediate"
    return child


def auxiliary_replay(child: dict, fit: dict, rows: list[dict], split: str) -> dict:
    """Score the simulated intermediate separately, never inside target NMSE."""
    if split not in {"train", "val"}:
        raise ValueError("Expected development data")
    revision = child["revision"]
    z, aux = revision["state"], revision["observed"]
    scale = revision["scale"]
    observations = solver._rows(rows, split)
    if aux in set().union(*child["graph"]["sources"].values()):
        raise ValueError("Measured history remains in the generated equations")
    # Preserve the parent's initial measurements. Only the new label is scored.
    evaluation = [
        row.model_copy(update={"targets": row.targets | {z: row.auxiliaries[aux]}})
        for row in observations
    ]
    result = solver._check_grid(
        child["graph"],
        child["formula"],
        evaluation,
        fit["parameters"],
        [z],
        np.array([scale]),
        curves=True,
    )
    if result["status"] != "scored":
        return {"reasons": [result["status"]]}
    curves = result["curves"]
    return {
        "reasons": [],
        "curves": curves,
        "nmse": checks.error(curves, {z: scale})[0],
        "grid_gap": result["maximum_scaled_grid_difference"],
    }


def _audit(child, fit, contract, rows, finding, before):
    """Require coupled forecasts, independently measured state and response."""
    audit = gates.finalize(
        child, fit, contract, rows, gates.assess(contract, child, fit, rows)
    )
    if audit["reasons"]:
        return audit
    info = child["revision"]
    z, target = info["state"], finding["target"]
    simulated = auxiliary_replay(child, fit, rows, "train")
    if simulated["reasons"]:
        return audit | {"reasons": simulated["reasons"]}
    curves = gates.replay(child, fit, rows, "train", contract)["curves"]
    measured = edits.contrasts(
        finding["pairs"], simulated.pop("curves"), {z: info["scale"]}
    )[z]
    response = edits.contrasts(finding["pairs"], curves, fit["scales"])[target]
    audit.update(
        intermediate=simulated, intermediate_contrast=measured, target_contrast=response
    )
    if simulated["nmse"] > checks.MEAN_LIMIT or not edits.adequate(
        measured, info["scale"]
    ):
        audit["reasons"].append("intermediate forecast or intervention discrepancy")
    if not edits.adequate(response, fit["scales"][target]):
        audit["reasons"].append("target contrast unresolved")
    if not audit["input_use"][info["driver"]]["sensitivity"]["targets"][target][
        "resolved"
    ]:
        audit["reasons"].append("no resolved effect on responding target")
    # This is an alternative observation model, not a nested residual correction.
    # Report changes event by event, including regressions on near-perfect curves.
    audit["comparison"] = {
        b["trajectory_id"]: {
            "supplied": checks.error([a], fit["scales"])[0],
            "generated": checks.error([b], fit["scales"])[0],
        }
        for a, b in zip(before["curves"], curves, strict=True)
    }
    # Comparing two free forecasts near zero error by their ratio alone is
    # unstable. Use the existing 1% of a training SD tolerance as an RMS floor.
    for event, loss in audit["comparison"].items():
        if loss["generated"] > max(
            checks.POINTWISE**2, edits.POLICY["event_loss_factor"] * loss["supplied"]
        ):
            audit["reasons"].append(f"{event} forecast worsened")
    return audit


def alternatives(
    parent: dict,
    fit: dict,
    rows: list[dict],
    contract: dict,
    finding: dict,
    before: dict,
) -> dict:
    """Enumerate replacements only when an omitted drive's response is explained."""
    solver._rows(rows, "train")
    target = finding.get("target")
    if (
        not target
        or finding["status"] != "abstain"
        or not finding.get("targets")
        or not edits.adequate(finding["targets"][target], fit["scales"][target])
    ):
        return {}
    driver, target = finding["driver"], finding["target"]
    sources = _ancestors(target, fit["effective_sources"])[1]
    if driver in sources or driver not in contract["required_inputs"]:
        return {}
    changed = set.intersection(
        *(set(p["changed_auxiliaries"]) for p in finding["pairs"])
    )
    units = contract["units"]
    trials = {}
    for aux in sorted(changed & sources):
        scale = float(np.std(np.concatenate([r["auxiliaries"][aux] for r in rows])))
        if scale <= 1e-8:
            continue
        for feedback in [None, *sorted(contract["targets"])]:
            for differences in (True, False):
                if differences and (
                    not units[aux]
                    or units[aux] != units[driver]
                    or (feedback and units[feedback] != units[aux])
                ):
                    continue
                info = {
                    "driver": driver,
                    "observed": aux,
                    "target": target,
                    "scale": scale,
                    "feedback": feedback,
                    "differences": differences,
                }
                info.update(_projection(rows, driver, aux, feedback, differences))
                key = f"intermediate-{len(trials) + 1:02d}"
                trial = trials[key] = {"proposal": info}
                if "reason" in info:
                    trial["audit"] = {"reasons": [info["reason"]]}
                    continue
                child = _substitute(parent, info, set(units))
                trial["spec"] = child
                pre = trial["preflight"] = construction.preflight(contract, child, rows)
                if pre["reasons"]:
                    trial["audit"] = {"reasons": pre["reasons"]}
                    continue
                params = child["formula"]["parameters"]
                estimated = trial["fit"] = {
                    "status": "fitted",
                    "parameters": params,
                    "scales": fit["scales"],
                    "graph_sha256": content_hash(child["graph"]),
                    "formula_sha256": content_hash(child["formula"]),
                    "effective_sources": solver._effective_sources(
                        child["graph"], child["formula"], params
                    ),
                }
                trial["audit"] = _audit(
                    child, estimated, contract, rows, finding, before
                )
    return trials
