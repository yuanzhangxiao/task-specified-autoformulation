"""Training admission and replay of a selected model from initial readings only."""

from __future__ import annotations

from math import isfinite

from autoformalism.research import candidate_fitting as fitting
from autoformalism.research import common_admission as gates
from autoformalism.research import (
    integrated_recovery,
    integrated_roster,
    interval_domain,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash


def _verify(contract: dict, spec: dict, fit: dict) -> None:
    """Refuse stale graph bindings and recompute effective links after fitting."""
    graph, formula = spec["graph"], spec["formula"]
    solver.validate_formula(graph, formula)
    p = fit["parameters"]
    if (
        fit["status"] != "fitted"
        or fit["graph_sha256"] != content_hash(graph)
        or fit["formula_sha256"] != content_hash(formula)
        or p.keys() != formula["parameters"].keys()
        or any(not isfinite(v) for v in p.values())
        or set(contract["targets"]) != fit["scales"].keys()
        or any(not isfinite(v) or v <= 0 for v in fit["scales"].values())
        or fit["effective_sources"] != solver._effective_sources(graph, formula, p)
        or integrated_roster.forbidden_uses(contract, spec)
    ):
        raise ValueError("Incompatible equation, contract or parameter vector")
    solver.replay_grid(fit["rk4_substeps"])


def admit(contract: dict, train: list, spec: dict, result: dict) -> list[str]:
    """Check the selected terminal and replay before ranking any candidate."""
    if (
        result["input_sha256"]
        != content_hash([{"required_inputs": [], **contract}, spec, train])
        or result["protocol"] != fitting.PROTOCOL
    ):
        raise ValueError("Wrong fit receipt for this graph or training set")
    action = result["decision"]["action"]
    if action != "retain":
        return [action]
    fit = result["fit"]
    if not result["numerical_agreement"] or not fit or not result["information"]:
        return ["unconfirmed terminal"]
    if result["information"]["status"] not in {"locally_constrained", "weak", "fixed"}:
        return ["unresolved sensitivity"]
    _verify(contract, spec, fit)
    if result.get("guarded"):
        interval = interval_domain.audit(
            contract, spec, fit["parameters"], train, fit["rk4_substeps"]
        )
        if interval["reasons"]:
            return interval["reasons"]
    report = integrated_recovery._selected(result)
    if report["contrasts"]["failures"] or report["contrasts"]["unresolved"]:
        return ["unresolved required input"]
    replay = gates.replay(spec, fit, train, "train", contract)
    if replay["reasons"]:
        return replay["reasons"]
    if replay["curves"] != result["curves"] or replay["nmse"] != result["nmse"]:
        raise ValueError("Training forecast changed on independent replay")
    public = gates.assess(contract, spec, fit, train)
    use = gates.qualify(contract, spec, fit, train, replay)
    return sorted(set(public["reasons"] + use["reasons"] + report["reasons"]))


def inputs(row: dict) -> dict:
    """Expose only the prescribed initial target readings and supplied signals."""
    return {
        "initial": {n: v[0] for n, v in row["targets"].items()},
        **{k: row[k] for k in ("time", "inputs", "auxiliaries", "covariates")},
    }


def predict(model: dict, events: list[dict]) -> list[dict]:
    """Run a sealed decision. No future target array is an admissible input."""
    if model.get("status") != "selected" or model.get(
        "artifact_sha256"
    ) != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"}):
        raise ValueError("Expected a sealed selected model")
    contract, spec, fit = model["contract"], model["spec"], model["fit"]
    _verify(contract, spec, fit)
    layout = model["layout"]
    rows = []
    for i, e in enumerate(events):
        if e.keys() != {"time", *layout} or any(
            set(e[k]) != set(layout[k]) for k in layout
        ):
            raise ValueError("Expected initial readings and declared signals only")
        rows.append(
            {
                "trajectory_id": f"train_replay_{i}",
                "targets": {k: [v] * len(e["time"]) for k, v in e["initial"].items()},
                **{k: e[k] for k in ("time", "inputs", "auxiliaries", "covariates")},
            }
        )
    # The training replay API checks both grids and sampled domains. Synthetic
    # constant target columns supply the initial values only. Discard all scores.
    replay = gates.replay(spec, fit, rows, "train", contract)
    if replay["reasons"]:
        raise ValueError(f"Forecast failed replay: {replay['reasons']}")
    if model.get("guarded"):
        interval = interval_domain.audit(
            contract, spec, fit["parameters"], rows, fit["rk4_substeps"]
        )
        if interval["reasons"]:
            raise ValueError(f"Forecast failed interval audit: {interval['reasons']}")
    return [r["predicted"] for r in replay["curves"]]
