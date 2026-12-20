"""Apply the same protected gain review to an already selected graph."""

from __future__ import annotations

from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.closed_response import dynamics
from scripts.forecast_all import issue
from scripts.graph_choice import policy
from scripts.graph_findings import replay
from scripts.graph_release import locks
from scripts.graph_speed import diagnostics, graph, solver
from scripts.orion_grouped import cold
from scripts.shape_response import criteria

from . import constraints, flow, local


def identity():
    return {
        "policy": content_hash(policy.identity()),
        "revision": "single-input-1",
        "sources": {
            p.parent.name + "/" + p.name: content_hash(p.read_text())
            for p in [
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (
                        constraints,
                        flow,
                        local,
                        graph,
                        solver,
                        diagnostics,
                        replay,
                        cold,
                    )
                ),
            ]
        },
    }


def training(option: dict, selected: dict, rows: list[dict]) -> dict:
    """Recheck the training state, avoiding comparisons with another parent."""
    if selected["name"] != "compact" or not selected["review"]["accept"]:
        raise ValueError("Need a selected compact graph")
    old = option["trials"][option["choices"]["protected"]]
    if old["model"] != selected["model"] or not old["audit"]["eligible"]:
        raise ValueError("Different parent")
    c = option["contract"]
    curves = dynamics.simulate(old["model"], [inputs(q) for q in rows])
    before = criteria.stage(rows, curves, c["scales"], c["driver"], c["domains"])
    if any(old["metrics"][k] != v for k, v in criteria.report(before).items()):
        raise ValueError("Parent replay mismatch")
    return before


def refine(
    root: Path, option: dict, selected: dict, rows: list[dict], *, protect: bool = False
) -> dict:
    """Fit one simple and one dynamic alternative per matched active input."""
    original = selected["model"]
    c = option["contract"]
    before = training(option, selected, rows)
    candidates = local.contrasts(rows, before, original)
    pin = {
        "parent": content_hash(selected),
        "option": content_hash(option),
        "protected_training": protect,
        "rows": content_hash(rows),
    }
    with _lock(root):
        code = identity()
        key = locks.pin(root, pin, code)
        attempts = {}
        for j, (name, keys) in enumerate(candidates.items()):
            for lag in (False, True):
                tag = f"driver-{j}-" + ("dynamic" if lag else "original")

                def fit(n=name, k=keys, dynamic=lag):
                    return local.attempt(
                        original, rows, c, before, n, k, dynamic, protect
                    )

                attempts[tag] = locks.stage(root, tag, key, fit)
        choice = local.choose(attempts)
        if identity() != code:
            raise ValueError("Changing revision source")
        return sealed_write(
            root / "decision.json",
            {
                "plan": key,
                "parent": pin["parent"],
                "public": selected["public"],
                "before": criteria.report(before),
                "contract": c,
                "model": original,
                "training_only": True,
                "attempts": attempts,
                "choice": choice,
                "unvaried": c["unvaried"],
                "scientific_assessment": "unresolved",
            },
        )


def load(root: Path, digest: str) -> dict:
    result = sealed_read(root / "decision.json")
    config = sealed_read(root / "plan.json")["config"]
    stamp = cold.check_plan(root, config, identity())
    if (
        result["artifact_sha256"] != digest
        or config["parent"] != result["parent"]
        or result["plan"] != stamp
        or not result["training_only"]
        or result["choice"] != local.choose(result["attempts"])
    ):
        raise ValueError("Different decision")
    for name, v in result["attempts"].items():
        trial = sealed_read(root / (name + ".json"))
        if trial["plan"] != stamp or trial["value"] != v:
            raise ValueError("Different gain trial")
    return result


def alternative(result: dict, trial: dict, requests: list[dict], *, independent=False):
    g = flow.InputGraph(result["model"], trial["driver"], trial["lag"])
    p = trial["point"]
    if (
        g.description(p) != trial["model"]
        or g.check(result["contract"], p) != trial["evidence"]["graph"]
    ):
        raise ValueError("Changed realization")
    if independent:
        return [g.independent(q, p, []) for q in requests]
    factor = trial["evidence"]["mesh"][-1]["factor"]
    values = solver.Solver(g, requests, [], factor=factor, tangent=False).predict(p)
    return local.preserve(g, requests, values)


def issue_one(result: dict, request: dict) -> dict:
    """Issue the selected option and retain the unedited forecast as a fallback."""
    c = result["contract"]

    def run(f):
        return issue._attempt(lambda: (f(), {}), request, c["domains"])

    parent = run(lambda: dynamics.simulate(result["model"], [request])[0])
    attempts = {"parent": parent}
    choice = result["choice"]
    if choice:
        trial = result["attempts"][choice]
        attempts[choice] = run(lambda: alternative(result, trial, [request])[0])
    selected = (
        choice if choice and attempts[choice]["status"] == "forecast" else "parent"
    )
    return {
        "attempts": attempts,
        "selected": selected,
        "fallback": bool(choice and selected != choice),
        "design": content_hash(request),
        "unsupported_input_changes": [
            x["name"]
            for x in c["extra"]
            if x["name"] in c["unvaried"]
            and any(t != x["origin"] for t in request["inputs"][x["name"]])
        ],
        "scientific_assessment": "unresolved",
    }
