"""Structural, observation and post-fit checks for the development search."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from autoformalism.research import staged_fitted_direction as local
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.freeze_contract import audit_structure
from autoformalism.research.pathway_family_screen import _superposition
from autoformalism.research.pathway_freeze_candidates import _brief
from autoformalism.research.preproposal_observed_gate import check_bound_memories
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.research.staged_fitted_direction import (
    audit_staged_directions,
    meal_effects,
)
from autoformalism.research.trajectory_basin_balance import check_transfer_balance

POINTWISE = 0.01
MEAN_LIMIT = 0.1


def _histories(graph: dict, rows: list[dict], scales: dict) -> dict:
    """Bound error when groups have indistinguishable causal observations.

    A common complete grid and identical upstream initial information and forcing
    prefixes suffice for equality. Including extra information only weakens this
    bound. Use the group mean for the smallest possible sum of squared errors.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r["time"])].append(r)
    bound = 0.0
    worst = {}
    for target, sd in scales.items():
        states, drivers = _ancestors(target, graph["sources"])
        initials = set()
        for state in states:
            rule = graph["initializers"].get(state, {})
            if "channel" in rule:
                initials.add(rule["channel"])
            initials.update(rule.get("public_initials", []))
            if rule.get("state_initials") or rule.get("scope") == "trajectory":
                raise ValueError("Unsupported individual or dependent initialization")
        peak = 0.0
        for times, group in groups.items():
            if len(group) < 2:
                continue
            labels = []
            traces = []
            for r in group:
                observed = r["targets"] | r["inputs"] | r["auxiliaries"]
                fixed = r["covariates"]
                labels.append(
                    tuple(
                        fixed[n] if n in fixed else observed[n][0]
                        for n in sorted(initials)
                    )
                )
                traces.append(
                    [
                        ([fixed[n]] * len(times) if n in fixed else observed[n])
                        for n in sorted(drivers)
                    ]
                )
            for j in range(len(times)):
                partition = defaultdict(list)
                for i, trace in enumerate(traces):
                    partition[(labels[i], *(x[j] for x in trace))].append(i)
                if len(partition) == len(group):
                    break
                for key, ids in enumerate(partition.values()):
                    for i in ids:
                        labels[i] = key
                    if len(ids) < 2:
                        continue
                    obs = np.array([group[i]["targets"][target][j] for i in ids])
                    if j:
                        bound += float(np.sum(((obs - obs.mean()) / sd) ** 2)) / (
                            len(times) - 1
                        )
                    gap = float(np.ptp(obs)) / 2
                    if gap > peak:
                        peak = gap
                        worst[target] = {
                            "minimum_max_error": peak,
                            "time": times[j],
                            "events": [
                                group[ids[i]]["trajectory_id"]
                                for i in (np.argmin(obs), np.argmax(obs))
                            ],
                            "pointwise_tolerance": POINTWISE * sd,
                        }
    return {
        "post_initial_nmse_lower_bound": bound / (len(rows) * len(scales)),
        "largest_gaps": worst,
        "pointwise_conflict": any(
            v["minimum_max_error"] > v["pointwise_tolerance"] for v in worst.values()
        ),
    }


def _thermal_routes(contract, edges):
    """Use public labels for a necessary role check, not a heat-law certificate."""
    (target,) = contract["targets"]
    sources = _ancestors(target, edges)[1]
    if roles := contract.get("thermal"):
        return {
            "feed temperature": sorted(sources & {roles["transport"]}),
            "jacket": sorted(sources & {roles["jacket"], roles["jacket_aux"]}),
            "concentration": sorted(
                sources & {roles["reaction"], roles["reaction_aux"]}
            ),
        }
    words = contract["descriptions"]
    return {
        role: sorted(
            n
            for n in sources
            if role in words[n].lower()
            and (role != "feed temperature" or "jacket" not in words[n].lower())
        )
        for role in ("feed temperature", "jacket", "concentration")
    }


def structure(contract: dict, spec: dict, edges: dict) -> dict:
    """Check the generated or effective graph against the same public contract."""
    graph = spec["graph"]
    if contract["mode"] == "transfer":
        balance = check_transfer_balance(
            {"provenance": {"case": contract["benchmark_id"]}, "evidence": {}},
            graph,
            spec["formula"],
        )
        source, sink = spec["evidence"]["transfer"]
        valid = (
            balance["status"] == "pass"
            and source in edges[sink]
            and sink in edges[sink]
        )
        return {
            "valid": valid,
            "transfer": balance,
            "violations": [] if valid else ["transfer or outlet"],
        }
    types = graph["variable_types"]
    latent = sorted(set(types) - set(contract["targets"]))
    coordinate = spec["evidence"].get("coordinate")
    desc = {
        "rhs_sources": edges,
        "latent_states": latent,
        "target_kinds": {n: types[n] for n in contract["targets"]},
        "initial_dependencies": {
            n: []
            if n == coordinate or types[n] == "algebraic"
            else graph["initializers"][n].get("public_initials", [])
            for n in latent
        },
    }
    report = audit_structure(contract, desc)
    if loss := contract.get("removal"):
        rate = loss["name"]
        if (
            types.get(rate) != "algebraic"
            or rate not in edges[loss["stock"]]
            or loss["baseline"] not in edges.get(rate, [])
            or not any(
                b["requirement_id"] == loss["id"]
                and set(b["memory_states"]) & set(edges.get(rate, []))
                for b in spec["evidence"].get("assignments", [])
            )
        ):
            report["violations"].append("missing delayed loss in balance")
    if contract["mode"] == "scalar":
        report["thermal_roles"] = _thermal_routes(contract, edges)
        if not all(report["thermal_roles"].values()):
            report["violations"].append("missing thermal driver role")
    else:
        bindings = spec["evidence"]["assignments"]
        expected = {
            p["requirement_id"]
            for p in contract["required_paths"]
            if p["kind"] == "delayed_path"
        }
        if {b["requirement_id"] for b in bindings if b["memory_states"]} != expected:
            report["violations"].append("missing required memory")
        try:
            check_bound_memories(
                edges, set(graph["initializers"]), _brief(contract)[1], bindings
            )
        except ValueError as e:
            report["violations"].append(str(e))
    report["valid"] = not report["violations"]
    return report


def preflight(contract: dict, spec: dict, rows: list[dict]) -> dict:
    """Separate a pointwise impossibility from the registered mean-error goal."""
    solver._rows(rows, "train")
    graph = spec["graph"]
    solver.validate_formula(graph, spec["formula"])
    public = structure(contract, spec, graph["sources"])
    if not public["valid"]:
        return {"public": public, "reasons": public["violations"]}
    scales = {
        n: max(float(np.std(np.concatenate([r["targets"][n] for r in rows]))), 1e-8)
        for n in contract["targets"]
    }
    history = _histories(graph, rows, scales)
    witness = None
    if contract["mode"] == "scalar" and len({tuple(r["time"]) for r in rows}) == 1:
        (target,) = contract["targets"]
        signals = sorted(_ancestors(target, graph["sources"])[1])
        measurements = [
            {
                "id": r["trajectory_id"],
                "time": r["time"],
                "targets": r["targets"],
                "supplied": r["inputs"] | r["auxiliaries"],
            }
            for r in rows
        ]
        pair = spec["evidence"].get("product")
        witness = _superposition(
            measurements,
            target,
            [target],
            signals,
            [tuple(pair)] if pair else [],
            POINTWISE * scales[target],
        )
    reasons = []
    if history["post_initial_nmse_lower_bound"] > MEAN_LIMIT:
        reasons.append("identical histories preclude the mean objective")
    return {
        "public": public,
        "histories": history,
        "superposition": witness,
        "strict_pointwise_excluded": bool(witness) or history["pointwise_conflict"],
        "reasons": reasons,
    }


def error(curves: list[dict], scales: dict) -> tuple[float, dict]:
    """Weight each event and target equally, excluding its initial sample."""
    losses = {
        k: float(
            np.mean(
                [
                    np.mean(
                        (np.subtract(r["predicted"][k], r["observed"][k])[1:] / sd) ** 2
                    )
                    for r in curves
                ]
            )
        )
        for k, sd in scales.items()
    }
    return float(np.mean(list(losses.values()))), losses


def replay(spec: dict, fit: dict, rows: list[dict], split: str, contract: dict) -> dict:
    """Verify the free forecast and domain on both grids at frozen coefficients."""
    parsed = solver._rows(rows, split)
    names = sorted(fit["scales"])
    substeps = fit.get("rk4_substeps", 2)
    result = solver._check_grid(
        spec["graph"],
        spec["formula"],
        parsed,
        fit["parameters"],
        names,
        np.array([fit["scales"][k] for k in names]),
        curves=True,
        substeps=substeps,
    )
    report = {
        "nmse": None,
        "per_target": {},
        "reasons": [],
        "features": {},
        "curves": [],
    }
    if result["status"] != "scored":
        report["reasons"].append(result["status"])
        return report
    report["curves"] = result["curves"]
    report["nmse"], report["per_target"] = error(result["curves"], fit["scales"])
    features = report["features"]
    features["grid_gap"] = result["maximum_scaled_grid_difference"]
    domain = contract["target_domains"]
    offsets = spec["evidence"].get("offsets", {})
    transfer = spec["evidence"].get("transfer")
    for steps in solver.replay_grid(substeps):
        model = solver._Rollout(spec["graph"], spec["formula"], names, steps)
        values = model.run(
            [model.record(r) for r in parsed],
            [fit["parameters"][k] for k in model.parameters],
        )
        for k, n in enumerate(names):
            minimum = min(float(y[k].min()) for y, _ in values)
            if (domain[n] != "unspecified" and minimum < -1e-10) or (
                domain[n] == "positive" and minimum <= 0
            ):
                report["reasons"].append(f"{n} domain")
            if n in offsets:
                residual = min(
                    float(np.min(y[k] - np.asarray(r.auxiliaries[offsets[n]])))
                    for (y, _), r in zip(values, parsed, strict=True)
                )
                features[f"min_component_{steps}"] = residual
                if residual < -1e-10:
                    report["reasons"].append(f"negative {n} contribution")
        if transfer:
            lo = min(float(x[model.states.index(transfer[0])].min()) for _, x in values)
            features[f"upstream_minimum_{steps}"] = lo
            if lo < -1e-10 or result["maximum_storage_gain_above_inflow_m3"] > 1e-8:
                report["reasons"].append("storage balance or upstream depth")
    report["reasons"] = sorted(set(report["reasons"]))
    return report


def _memory_response(contract: dict, spec: dict, fit: dict, rows: list[dict]) -> dict:
    """Measure leading gains through assigned memories, allowing either sign."""
    training = solver._rows(rows, "train")
    scales = local._scales(training)
    model = local._Linearization(
        spec["graph"], spec["formula"], fit, sorted(contract["targets"])
    )
    bindings = {
        b["requirement_id"]: b["memory_states"] for b in spec["evidence"]["assignments"]
    }
    dt = min(float(np.median(np.diff(row.time))) for row in training)
    evidence = {}
    for path in contract["required_paths"]:
        if path["kind"] != "delayed_path":
            continue
        rid, src, dst = path["requirement_id"], path["source"], path["target"]
        transfer = model.transfer(src, dst, bindings[rid])
        info = local._measured(transfer, scales[src] / scales[dst], dt)
        gain = info["scaled_gain"]
        evidence[rid] = info | {
            "states": bindings[rid],
            "resolved": gain is not None and abs(gain) > local.DETECTION,
        }
    return evidence


def directed_peak(record: dict, sign: int) -> float:
    """Return the largest change in the declared direction, including reversals."""
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("Expected a signed intervention direction")
    key = "peak_delta" if sign == 1 else "minimum_delta"
    value = record.get(key)
    if type(value) not in (int, float) or not np.isfinite(value):
        return 0.0
    return sign * value


def training_checks(contract: dict, spec: dict, fit: dict, rows: list[dict]) -> dict:
    """Recheck paths, local signs and paired effects without using validation."""

    report = replay(spec, fit, rows, "train", contract)
    paths = structure(contract, spec, fit["effective_sources"])
    report["features"]["fitted_paths"] = paths
    report["features"]["external_inputs_by_target"] = {
        target: sorted(
            _ancestors(target, fit["effective_sources"])[1]
            & set(contract["external_inputs"])
        )
        for target in contract["targets"]
    }
    report["reasons"].extend(paths["violations"])
    if report["nmse"] is None or report["nmse"] > MEAN_LIMIT:
        report["reasons"].append("training mean error above limit")
    if contract["mode"] == "transfer" and any(
        v == 0 for k, v in fit["parameters"].items() if k.startswith("gain_")
    ):
        report["reasons"].append("inactive transfer or discharge")
    if contract["mode"] == "system" and paths["valid"] and report["curves"]:
        rules = contract["directions"]
        if not rules:
            delayed = any(
                p["kind"] == "delayed_path" for p in contract["required_paths"]
            )
            response = _memory_response(contract, spec, fit, rows) if delayed else {}
            report["features"]["memory_response"] = response
            if delayed and (
                not response or not all(r["resolved"] for r in response.values())
            ):
                report["reasons"].append("unresolved memory response")
            loss = contract.get("removal")
            if loss and (response[loss["id"]]["scaled_gain"] or 0) >= 0:
                report["reasons"].append("unresolved negative balance response")
            report.pop("curves")
            return report
        signs = audit_staged_directions(
            spec["graph"],
            spec["formula"],
            fit,
            rows,
            rules,
            spec["evidence"]["assignments"],
        )
        report["features"]["direction_check"] = signs
        if signs["status"] != "pass":
            report["reasons"].append("local direction " + signs["status"])
        for rule in rules:
            if rule["kind"] != "causal_response":
                continue
            # Legacy source-only removal diagnostics predate signed rules.
            sign = rule.get("expected_sign", 1 if "driver" not in rule else None)
            if type(sign) is not int or sign not in (-1, 1):
                report["reasons"].append("unresolved intervention direction")
                continue
            if "driver" in rule and rule["driver"] != rule["source"]:
                report["reasons"].append("inconsistent intervention driver")
                continue
            entry = spec | {"fit": fit | {"constrained_targets": sorted(fit["scales"])}}
            effects = meal_effects(entry, rows, report["curves"], rule)
            report["features"]["remove_" + rule["source"]] = effects
            if not effects or any(
                x["status"] != "scored"
                or not x["counterfactual_domain_passed"]
                or directed_peak(x, sign)
                <= max(
                    x["maximum_effect_grid_difference"],
                    1e-8 * fit["scales"][rule["target"]],
                )
                for x in effects.values()
            ):
                direction = "positive" if sign == 1 else "negative"
                report["reasons"].append(f"unverified {direction} intervention effect")
    report.pop("curves")
    return report
