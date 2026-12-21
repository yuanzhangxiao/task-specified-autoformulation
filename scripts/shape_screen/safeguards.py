"""Check a one-gain diagnostic independently with existing training safeguards.

A pass merits full refitting. The original forecast stays registered.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from autoformalism.research import prose_reader
from autoformalism.research import trajectory_function_fitting as solver
from scripts import recovery_admission
from scripts.curve_families import fit, grammar, parents, search
from scripts.orion_unified import integrated


def case(record, rows, prompt):
    """Reconstruct only an earlier machine-readable contract without new assumptions."""
    reading = prose_reader.incumbent(prompt, rows)
    if reading is None:
        raise ValueError("No unambiguous inherited contract")
    contract = reading[1]
    payload = integrated.extract(record["method"], record["model"])
    if (
        payload.get("contract", contract) != contract
        or set(contract["targets"]) != set(record["layout"]["initial"])
        or contract["target_domains"] != record["domains"]
    ):
        raise ValueError("Contract changed")
    spec = deepcopy(payload["spec"])
    spec["formula"]["parameters"] = record["parameters"].copy()
    spec.pop("initial_nmse", None)
    solver.validate_formula(spec["graph"], spec["formula"])
    return {"contract": contract, "rows": rows, "spec": spec}


def materialize(spec, aliases, site, scales, proposal):
    """Rebuild the exact winning direction as one typed equation."""
    if site.mode not in ("rate", "algebraic"):
        raise ValueError("Expected one additive edit")
    inverse = {v: k for k, v in aliases.items()}
    if len(inverse) != len(aliases):
        raise ValueError("Ambiguous alias")
    equation = inverse[site.name]
    bound = proposal["binding"]
    node = grammar.compile_shape(bound["family"])
    args = []
    for arg in bound["arguments"]:
        name = inverse.get(arg, arg)
        if arg not in site.sources or name not in spec["graph"]["sources"][equation]:
            raise ValueError("New source in fixed graph")
        center, size = scales[arg]
        if not np.isfinite(center) or not np.isfinite(size) or size <= 0:
            raise ValueError("Invalid coordinate")
        args.append(f"tanh(({name}-({float(center)!r}))/({float(size)!r}))")
    if not 1 <= len(args) <= 2:
        raise ValueError("Expected one or two arguments")
    expression = grammar.bind(node, bound["scale"], *args)
    amended, key = search.append(spec, equation, expression)
    value = proposal["gain"] * proposal["best"]["fraction"]
    if not np.isfinite(value):
        raise ValueError("Invalid gain")
    amended["formula"]["parameters"][key] = value
    solver.validate_formula(amended["graph"], amended["formula"])
    return amended, {"new_term": expression, "coefficient": key, "value": value}


def replay(box, spec, parts, expected):
    """All outputs including those downstream of an algebraic change are replayed."""
    engine = parents.engine(box, spec, parts)
    report, _, _ = fit._audit(engine, engine.formula["parameters"])
    if not np.isclose(expected, report["nmse"], atol=1e-10, rtol=1e-5):
        raise ValueError("Typed replay disagrees with the one-gain forecast")
    return report


def summary(value):
    return {k: value[k] for k in ("nmse", "per_target", "grid_gap", "reasons")} | {
        "shape": value["response_shape"]["status"]
    }


def assess(box, aliases, site, scales, proposal, baseline, parts):
    if not proposal.get("best"):
        return {"status": "no verified gain"}
    try:
        amended, update = materialize(box["spec"], aliases, site, scales, proposal)
    except ValueError as error:
        return {"status": "not expressible", "reason": str(error)}
    before, _ = recovery_admission.screen(box["contract"], amended, box["rows"])
    if before:
        return {"status": "preflight", "reasons": before}
    try:
        record = replay(box, amended, parts, proposal["best"]["loss"])
    except ArithmeticError as error:
        return {"status": "numerical", "reason": str(error)}
    reasons = fit.protections(baseline, record)
    if reasons:
        status = "flagged"
    elif record["nmse"] >= baseline["nmse"] - max(1e-12, baseline["nmse"] * 1e-9):
        status = "no improvement"
    else:
        status = "eligible for refit"
    return {
        "status": status,
        "change": update,
        "violations": reasons,
        "inherited_flags": fit.protections(baseline, baseline),
        "audit": summary(record),
    }
