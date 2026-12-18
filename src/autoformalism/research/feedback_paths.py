"""Training-only edge interventions on a frozen fit with a measured input pair.

A substituted observation can draw on later samples. Return aggregate evidence
only, never a deployable graph, parameter vector or substituted prediction.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from itertools import count
from math import isfinite

from autoformalism.research import (
    common_admission,
    common_input_revision,
    interval_domain,
    intervention_guards,
    paired_levels,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.research.structural_span import Family
from autoformalism.staged_topology import content_hash


def _verify(spec, fit, train, pair, source) -> Family:
    """Reject stale graphs, parameters and comparisons before running probes."""
    rows = solver._rows(train, "train")
    names = sorted(rows[0].targets)
    graph = spec["graph"]
    formula = solver.validate_formula(graph, spec["formula"])
    params = fit["parameters"]
    solver.replay_grid(fit.get("rk4_substeps", 2))
    if (
        fit.get("status") != "fitted"
        or fit.get("graph_sha256") != content_hash(graph)
        or fit.get("formula_sha256") != content_hash(formula)
        or params.keys() != formula["parameters"].keys()
        or not all(isfinite(v) for v in params.values())
        or set(fit["scales"]) != set(names)
        or not all(isfinite(v) and v > 0 for v in fit["scales"].values())
        or fit.get("effective_sources")
        != solver._effective_sources(graph, formula, params)
    ):
        raise ValueError("Unverified fit or active edges")
    if source not in names or pair["target"] not in names:
        raise ValueError("Probes require observed outputs")
    matches = common_input_revision.schedule_pairs(train, pair["driver"])
    if not any(all(pair[k] == p[k] for k in ("on", "off", "start")) for p in matches):
        raise ValueError("No matching training comparison")
    return Family(spec, names)


def _measure(spec, fit, train, pair, contract) -> tuple[dict, list]:
    """Replay both resolutions and screen domain failures before scoring."""
    replay = common_admission.replay(spec, fit, train, "train", contract)
    reasons = replay["reasons"]
    if reasons:
        return {"status": "abstained", "reason": ", ".join(reasons)}, []
    domains = contract["target_domains"]
    intervals = all(d in {"nonnegative", "positive"} for d in domains.values())
    if intervals:
        check = interval_domain.audit(
            contract, spec, fit["parameters"], train, fit.get("rk4_substeps", 2)
        )
        if check["status"] != "passed":
            return {"status": "abstained", "reason": ", ".join(check["reasons"])}, []
    channels = paired_levels.assess(replay["curves"], pair)
    for name, metrics in channels.items():
        metrics["panel_rmse"] = float(
            replay["per_target"][name] ** 0.5 * fit["scales"][name]
        )
    return {
        "status": "scored",
        "interval_checked": intervals,
        "grid_gap": replay["features"]["grid_gap"],
        "channels": channels,
    }, replay["curves"]


def _compare(before: dict, after: dict, scales: dict, free: dict | None = None) -> dict:
    """Suppress directions below measured grid drift and interpolation effects."""
    verdicts = {}
    for n, scale in scales.items():
        verdicts[n] = {}
        for metric, factor in (("panel_rmse", 1), ("change_rmse", 2)):
            old = before["channels"][n][metric]
            new = after["channels"][n][metric]
            gap = factor * scale * (before["grid_gap"] + after["grid_gap"])
            if free is not None:
                gap += abs(old - free["channels"][n][metric])
            verdicts[n][metric] = (
                "lower_error"
                if old - new > gap
                else "higher_error"
                if new - old > gap
                else "unresolved"
            )
    return verdicts


def _conditional(
    spec, fit, train, pair, contract, family, before, curves, source, target
):
    """Redirect one active edge only. Keep all other uses of the state dynamic."""
    row = train[0]
    used = set(family.parameters) | set(family.equations) | set(family.forcing)
    for field in ("inputs", "targets", "auxiliaries", "covariates"):
        used.update(row[field])
    alias = next(f"feedback{i}" for i in count() if f"feedback{i}" not in used)
    tree = deepcopy(family.equations[target])
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == source:
            node.id = alias
    graph = deepcopy(spec["graph"])
    graph["sources"][target] = [
        alias if n == source else n for n in graph["sources"][target]
    ]
    formula = deepcopy(spec["formula"])
    formula["equations"][target] = ast.unparse(tree)
    probe = spec | {"graph": graph, "formula": solver.validate_formula(graph, formula)}
    result = {}
    for arm, key in (("interpolated", "predicted"), ("observed_driver", "observed")):
        forced = [
            row | {"auxiliaries": row["auxiliaries"] | {alias: curve[key][source]}}
            for row, curve in zip(train, curves, strict=True)
        ]
        stats, _ = _measure(probe, fit, forced, pair, contract)
        if stats["status"] != "scored":
            return {"status": "abstained", "reason": f"{arm}: {stats['reason']}"}
        result[arm] = stats
    return result | {
        "status": "scored",
        "comparison": _compare(
            result["interpolated"], result["observed_driver"], fit["scales"], before
        ),
    }


def _removal(spec, fit, train, pair, contract, family, before, source) -> dict:
    driver = pair["driver"]
    gain = intervention_guards._direct(family, driver, source)
    if gain is None or driver not in fit["effective_sources"][source]:
        return {
            "status": "abstained",
            "gain": None,
            "reason": "No active exclusive direct gain",
        }
    result = {"gain": gain, "value": fit["parameters"][gain]}
    frozen = fit | {"parameters": fit["parameters"] | {gain: 0.0}}
    try:
        after, _ = _measure(spec, frozen, train, pair, contract)
    except (ArithmeticError, RuntimeError, ValueError):
        return result | {"status": "abstained", "reason": "Removal replay unavailable"}
    if after["status"] == "scored":
        result["comparison"] = _compare(before, after, fit["scales"])
    return result | after


def assess(
    spec: dict,
    fit: dict,
    train: list[dict],
    pair: dict,
    source: str,
    *,
    contract: dict | None = None,
) -> dict:
    """Measure possible compensation around a channel nominated on fitting data.

    Each probe acts on the same unmodified baseline. Intervene on measured
    inputs to the nominated equation, and on its direct uses by other modeled
    equations (including hidden relays feeding measured outputs).
    """
    family = _verify(spec, fit, train, pair, source)
    names = family.targets
    if contract is None:
        contract = {
            "targets": names,
            "target_domains": dict.fromkeys(names, "unspecified"),
        }
    if (
        set(contract["targets"]) != set(names)
        or set(contract["target_domains"]) != set(names)
        or any(
            d not in {"nonnegative", "positive", "unspecified"}
            for d in contract["target_domains"].values()
        )
    ):
        raise ValueError("Expected matching target domains")
    spec = {"evidence": {}} | spec
    result = {
        "training_only": True,
        "diagnostic_only": True,
        "causal_attribution": False,
        "source": source,
        "driver": pair["driver"],
        "target": pair["target"],
        "upstream": [],
        "removal": {
            "status": "abstained",
            "gain": None,
            "reason": "Baseline unavailable",
        },
    }
    before, curves = _measure(spec, fit, train, pair, contract)
    if before["status"] != "scored":
        return result | before
    result["baseline"] = before
    removal = _removal(spec, fit, train, pair, contract, family, before, source)
    result["removal"] = removal
    active = fit["effective_sources"]
    reach = {n: _ancestors(n, active)[0] for n in names}
    for target in sorted(active):
        measured = sorted(n for n in names if target in reach[n])
        if not measured:
            continue
        for origin in sorted(set(active[target]).intersection(names)):
            if origin == target or source not in (origin, target):
                continue
            try:
                stats = _conditional(
                    spec,
                    fit,
                    train,
                    pair,
                    contract,
                    family,
                    before,
                    curves,
                    origin,
                    target,
                )
            except (ArithmeticError, RuntimeError, ValueError):
                stats = {
                    "status": "abstained",
                    "reason": "Conditional replay unavailable",
                }
            result["upstream"].append(
                {"source": origin, "target": target, "downstream": measured} | stats
            )
    if all(probe["status"] == "abstained" for probe in [removal, *result["upstream"]]):
        return result | {"status": "abstained", "reason": "No usable path probe"}
    return result | {"status": "scored"}
