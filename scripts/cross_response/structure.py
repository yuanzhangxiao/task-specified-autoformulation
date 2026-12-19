"""Shared equation operations for intervention response experiments."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research import (
    fitting_input_support,
    input_contrast_revision,
    integrated_forecast,
)
from autoformalism.research import (
    trajectory_function_fitting as solver,
)
from autoformalism.staged_topology import content_hash
from scripts import conditional_coefficients


def verify(model: dict) -> None:
    """Check fitted identities, including parameter-dependent effective edges."""
    if model["status"] != "selected" or model["artifact_sha256"] != content_hash(
        {k: v for k, v in model.items() if k != "artifact_sha256"}
    ):
        raise ValueError("Unbound incumbent")
    integrated_forecast._verify(model["contract"], model["spec"], model["fit"])


def bind(parent: dict, spec: dict, parameters: dict, label: str) -> dict:
    """Bind one trial model for the internal forecasting interface.

    The envelope is needed to replay a trial. Eligibility is an independent step.
    """
    graph, formula = spec["graph"], spec["formula"]
    fit = {
        **parent["fit"],
        "parameters": parameters,
        "graph_sha256": content_hash(graph),
        "formula_sha256": content_hash(formula),
        "effective_sources": solver._effective_sources(graph, formula, parameters),
    }
    payload = {k: v for k, v in parent.items() if k != "artifact_sha256"}
    payload.update(
        spec=spec,
        fit=fit,
        id=label,
        pin=content_hash([parent["artifact_sha256"], label, spec, fit]),
    )
    model = dict(payload, artifact_sha256=content_hash(payload))
    verify(model)
    return model


def ancestry(spec: dict, target: str) -> set[str]:
    """Parameters reaching the target through dynamic, algebraic or initial links."""
    graph, formula = spec["graph"], spec["formula"]
    parser = RestrictedParser()
    seen, params = set(), set()
    pending = [target]
    while pending:
        node = pending.pop()
        if node in seen or node not in graph["sources"]:
            continue
        seen.add(node)
        pending.extend(graph["sources"][node])
        pending.extend(graph["initializers"].get(node, {}).get("state_initials", ()))
        for field in ("equations", "initializers"):
            if node in formula[field]:
                expr = parser.parse(formula[field][node], location=node)
                params.update(expr.symbols & formula["parameters"].keys())
    return params


def isolated(model: dict, rows: list[dict], target: str) -> list[str]:
    """Restrict the warm start to coordinates that cannot affect another output."""
    spec, c = model["spec"], model["contract"]
    private = ancestry(spec, target)
    for name in set(c["targets"]) - {target}:
        private.difference_update(ancestry(spec, name))
    support = fitting_input_support.analyze_support(c, spec, rows)
    return sorted(private - set(support["fixed"]))


def linear(model: dict, rows: list[dict], target: str) -> list[str]:
    """Conditional affinity uses the actual equations through every RK stage."""
    return conditional_coefficients.choose(model["spec"], isolated(model, rows, target))


def duration(rows: list[dict], pair: dict) -> tuple[float, float]:
    """Input spacing and time to the observed largest response, in public units."""
    row = next(r for r in rows if r["trajectory_id"] == pair["on"])
    spacing = float(np.median(np.diff(row["time"])))
    lag = pair["peak_time"] - row["time"][pair["start"]]
    return spacing, max(spacing, float(lag))


def expand(
    model: dict, rows: list[dict], pair: dict, driver: str, form: str, tau: float | None
) -> dict:
    """Add one public input directly or via a stable memory initialized at rest."""
    external = model["contract"]["external_inputs"]
    if driver not in external:
        raise ValueError("Unknown external input")
    initial = [float(row["inputs"][driver][0]) for row in rows]
    options = {"status": "revise", "target": pair["target"], "driver": driver}
    if len(set(initial)) == 1:
        options["baseline"] = initial[0]
    names = {n for fields in model["layout"].values() for n in fields}
    spec = input_contrast_revision.edit(
        model["spec"], model["fit"], options, form, names
    )
    theta = spec["formula"]["parameters"]
    if form != "direct":
        if tau is None or not math.isfinite(tau) or tau <= 0:
            raise ValueError("Expected a positive time constant")
        # edit() inserts the rate before all gains.
        theta[spec["revision"]["free"][0]] = -math.log(tau)
    return bind(model, spec, dict(theta), f"{form}/{driver}/{tau}")


def complexity(model: dict) -> tuple[int, int, int]:
    spec = model["spec"]
    graph = spec["graph"]
    return (
        len(graph["variable_types"]),
        len(spec["formula"]["parameters"]),
        sum(map(len, graph["sources"].values())),
    )
