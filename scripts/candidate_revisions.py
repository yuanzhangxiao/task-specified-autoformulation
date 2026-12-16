"""One bounded construction step after a public training fit.

Keep the original candidate intact. Only a missing route or a settled repeated
miss opens an edit. Re-evaluate the original features even if a child nominates
different ones. This experiment does not select on held-out data.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from autoformalism.research import (
    candidate_fitting as fitting,
)
from autoformalism.research import (
    common_admission as gates,
)
from autoformalism.research import (
    common_input_revision as paths,
)
from autoformalism.research import (
    input_contrast_revision as edits,
)
from autoformalism.research import (
    observed_intermediate as intermediate,
)
from autoformalism.research import (
    trajectory_function_fitting as solver,
)
from autoformalism.staged_topology import content_hash

MAX_FILTERS = 4


def _route(contract: dict, spec: dict, train: list, parent: dict) -> dict:
    """Try a generated intermediate when the observed history explains a contrast."""
    missing = parent["support"]["missing_inputs"]
    if len(missing) != 1 or parent["support"]["missing"]:
        return {"reason": "requires a different structural edit", "proposals": []}
    # The fitter explicitly refused this graph. Replaying constructor values
    # can inform a proposal, but cannot make this parent eligible.
    params = spec["formula"]["parameters"]
    start = {
        "status": "fitted",
        "parameters": params,
        "graph_sha256": content_hash(spec["graph"]),
        "formula_sha256": content_hash(spec["formula"]),
        "scales": {
            n: max(
                1e-8, float(np.std(np.concatenate([r["targets"][n] for r in train])))
            )
            for n in contract["targets"]
        },
        "effective_sources": solver._effective_sources(
            spec["graph"], spec["formula"], params
        ),
    }
    replay = gates.replay(spec, start, train, "train", contract)
    finding = paths.nominate(spec, train, replay=replay | {"scales": start["scales"]})
    candidates = finding.pop("candidates")
    result = {"finding": finding, "proposals": [], "reason": finding["reason"]}
    if finding["driver"] != missing[0] or replay["reasons"]:
        return result
    if candidates:
        # Direct, delayed and combined paths for an unexplained contrast.
        result["proposals"] = [
            {"name": c["revision"]["form"], "spec": c} for c in candidates
        ]
        return result
    trials = intermediate.alternatives(spec, start, train, contract, finding, replay)
    result["screen"] = {
        name: {"proposal": a["proposal"], "reasons": a["audit"]["reasons"]}
        for name, a in trials.items()
    }
    eligible = [
        (len(a["spec"]["revision"]["free"]), a["audit"]["nmse"], name)
        for name, a in trials.items()
        if not a["audit"]["reasons"]
    ]
    if eligible:
        name = min(eligible)[-1]
        result["proposals"] = [{"name": name, "spec": trials[name]["spec"]}]
        result["reason"] = "generate the measured intermediate"
        result["baseline"] = replay
    return result


def _filters(contract: dict, spec: dict, train: list, parent: dict) -> list[dict]:
    """Rank sources by distinct affected events with a change before the miss."""
    points = parent["feedback"]["persistent"]
    by_id = {r["trajectory_id"]: r for r in train}
    names = set(train[0]["inputs"] | train[0]["auxiliaries"] | train[0]["covariates"])
    dt = max(float(np.max(np.diff(r["time"]))) for r in train)
    span = float(np.median([r["time"][-1] - r["time"][0] for r in train]))
    offers = []
    for target in sorted({p["target"] for p in points}):
        if spec["graph"]["variable_types"][target] != "differential":
            continue
        affected = [p for p in points if p["target"] == target]
        for driver in [target, *sorted(contract["external_inputs"])]:
            # Only the simulated output may drive the new ODE. Observations
            # determine the affected events, never the forcing history.
            field = "targets" if driver == target else "inputs"
            changed = set()
            for p in affected:
                key = p["trajectory_id"]
                values = by_id[key][field][driver][: p["index"] + 1]
                if max(values) != min(values):
                    changed.add(key)
            if changed:
                offers.append((-len(changed), target, driver, field, sorted(changed)))
    proposals = []
    for i, (_, target, driver, field, changed) in enumerate(
        sorted(offers)[:MAX_FILTERS]
    ):
        finding = {
            "status": "revise",
            "target": target,
            "driver": driver,
            "baseline": float(np.median([r[field][driver][0] for r in train])),
        }
        child = edits.edit(spec, parent["fit"], finding, "filtered", names)
        rate = child["revision"]["free"][0]
        child["formula"]["parameters"][rate] = -0.5 * float(np.log(dt * span))
        proposals.append({"name": f"filter-{i:02}", "spec": child, "events": changed})
    return proposals


def propose(contract: dict, spec: dict, train: list, parent: dict) -> dict:
    """Choose an action from the bound fit receipt without a task identifier."""
    solver._rows(train, "train")
    digest = content_hash([{"required_inputs": [], **contract}, spec, train])
    if parent["input_sha256"] != digest or parent["protocol"] != fitting.PROTOCOL:
        raise ValueError("Wrong fit for this graph or training fold")
    action = parent["decision"]["action"]
    if action != parent["feedback"]["action"]:
        raise ValueError("Inconsistent decision and feedback")
    if contract.get("balance") or contract.get("mode") == "isolated":
        return {"reason": "preserve balance equations", "proposals": []}
    if action == "repair_path":
        return _route(contract, spec, train, parent)
    if (
        parent["feedback"].get("shared_decay", {}).get("action")
        == "review_shared_rates"
    ):
        # This local challenge has its own restricted fit and replay. It
        # cannot enter the ordinary automatic promotion competition.
        return {
            "reason": "test independent timing under protected training limits",
            "decay_trial": True,
            "proposals": [],
        }
    if action != "review_equations":
        return {"reason": parent["feedback"]["next_step"], "proposals": []}
    points = parent["feedback"]["persistent"]
    if (
        not parent["numerical_agreement"]
        or not points
        or points != parent["decision"]["persistent"]
    ):
        raise ValueError("Missing stable evidence for equation review")
    proposals = _filters(contract, spec, train, parent)
    if proposals:
        control = deepcopy(spec)
        control["formula"]["parameters"] = dict(parent["fit"]["parameters"])
        proposals.insert(0, {"name": "refit", "spec": control})
    return {"reason": "compare refitting with one added memory", "proposals": proposals}
