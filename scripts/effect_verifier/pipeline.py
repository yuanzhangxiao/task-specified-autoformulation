"""Evaluate a public contract against training fits, independently of selection."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.feedback_paths.public import Brief
from scripts.hypothesis_selection import policy
from scripts.joint_construction import decide
from scripts.mechanism_effects import directions, measure, routes, stability, system
from scripts.mechanism_scope import admission
from scripts.process_evidence import coordinates, determine, optimize

from . import checks, contract
from .language import Atom


def _responses(spec, region, data, loss):
    try:
        pair = measure.checked(spec, data, loss)
    except ArithmeticError as exc:
        unavailable = {
            "status": "unresolved",
            "reason": str(exc),
            "endpoint": "level" if spec.observation is not None else "rate",
        }
        return unavailable, unavailable
    observed = measure.report(spec, pair, region)
    split = routes.split(spec, region, pair.steps)
    if stability.flagged(split):
        split = stability.repeat(spec, region, pair.steps, False)
    return observed, split


def _recovery(b, rows, curves, p, probes):
    out = {}
    for a in sorted(probes):
        if a.kind != "adaptation":
            continue
        response = determine.recovery(b, rows, curves, asdict(a), p)
        out[a.source, a.target] = {
            k: response[k]
            for k in (
                "status",
                "counts",
                "views",
                "reasons",
                "internal",
                "prior_absolute",
            )
        }
    return out


def assemble(b, rows, data, record, probes: set[Atom], stored=None):
    """Reusable entry point for a numerically admissible, typed fitted equation.

    The normal path recomputes edges and interventions. 'stored' is reserved
    for a replay of digest-verified model, schedule and effect receipts.
    """
    if record["result"]["issues"]:
        raise ValueError("Unqualified fitted equation")
    theta = np.asarray(record["result"]["theta"], dtype=float)
    if theta.ndim != 1 or not np.isfinite(theta).all():
        raise ValueError("Invalid parameter vector")
    opt = record["option"]
    loss = record["result"]["loss"]
    if not 0 <= loss < np.inf:
        raise ValueError("Bad training loss")
    if stored is None:
        spec = system.fitted(b, data.mesh, record)
        if "model" in opt:
            m = graph.restore(b, opt["model"])
            field = integrate.Field.build(b, m)
            x, info = fit.check(field, data.mesh, theta)
            if info["issues"]:
                raise ValueError("Invalid replay")
            edges = fit.edge_profile(field, data.mesh, x, theta)
            region = directions.field_bounds(b, data.mesh, m, theta)
        else:
            link = coordinates.Link.restore(b, opt["readout"])
            info = optimize.audit_link(b, data, link, theta)
            if info["issues"]:
                raise ValueError("Invalid readout")
            edges = info["edges"]
            region = directions.observation_bounds(b, link, theta)
        record = record | {"result": record["result"] | {"edges": edges}}
        observation, parts = _responses(spec, region, data, loss)
    else:
        observation, parts = stored
        if not np.isclose(loss, observation["training"], atol=1e-10, rtol=1e-8):
            raise ValueError("Mismatched effect receipt")
    flow, profile, cost, safe = determine.common(b, rows, record)
    recovery = {}
    if any(a.kind == "adaptation" for a in probes):
        x = optimize.trajectory(b, data, opt, theta)
        if not np.isclose(optimize.score(data, x, [])[0], loss, atol=1e-10, rtol=1e-8):
            raise ValueError("Changed training fit")
        curves = data.mesh.outputs(
            x, [integrate.inputs(r) for r in rows], b.task.names("targets")
        )
        recovery = _recovery(b, rows, curves, profile, probes)
    return checks.Model(
        profile, flow, theta.tolist(), safe, recovery, observation, parts
    ), cost


def bind(scope: dict, b: Brief):
    """Freeze roles after resolving language. A selector needs no scientific prose."""
    if scope["formal"] != [list(c) for c in b.clauses()] or scope["inputs"] != list(
        b.required
    ):
        raise ValueError("Public contract drift")
    rows = []
    for item in scope["checks"]:
        a = contract.atom(item)
        if (
            item["role"] not in contract.BINDING
            or a.source not in b.keys
            or a.target not in b.y
        ):
            raise ValueError("Incompatible obligation")
        rows.append((a, item["role"], item["citation"]))
    if len(set(rows)) != len(rows):
        raise ValueError("Duplicate obligation")
    optional = {contract.atom(r) for r in scope["readings"] if r["role"] == "optional"}
    if any(a.source not in b.keys or a.target not in b.y for a in optional):
        raise ValueError("Unknown optional endpoint")
    complete = bool(
        rows
        and scope["coverage"]["cited_all_bullets"]
        and not scope["coverage"]["unbound"]
        and not scope["issues"]
    )
    return sorted(rows), sorted(optional), complete


def grade(
    b: Brief,
    scope: dict,
    m: checks.Model,
    key: str,
    loss: float,
    cost: tuple,
    mode: checks.Policy = "effects",
):
    """Never include optional hypotheses in a penalty, signature or tie break."""
    needed, extras, _ = bind(scope, b)
    tests = [admission.formal(b, m.profile)]
    for a, role, line in needed:
        out = checks.assess(m, a, role, mode)
        tests.append(out | {"citation": line})
    optional = [checks.assess(m, a, "optional", mode) for a in extras]
    signature = policy.signature(m.profile, tests)
    return policy.Candidate(key, loss, cost, signature, tuple(tests), ()), optional


def select(pool: list[policy.Candidate], covered: bool):
    """Same rule as the earlier benchmark. Hide partial frontiers from endorsements."""
    if any(r["role"] not in contract.BINDING for c in pool for r in c.findings):
        raise ValueError("An optional claim reached selection")
    if (
        len({tuple((r["role"], r.get("citation")) for r in c.findings) for c in pool})
        > 1
    ):
        raise ValueError("Inconsistent roles or citations")
    result = decide.select(pool, covered)
    if not covered:
        result.update(supported=[], checklist_in_band=[])
    if result["primary"]["supported"] != bool(result["checklist_in_band"]):
        raise ValueError("Selection and scientific endorsement disagree")
    status = Counter(c.grade("protected") for c in pool)
    return {
        k: result[k]
        for k in (
            "primary",
            "reference",
            "scientific",
            "decision",
            "band",
            "qualified",
            "supported",
            "checklist_in_band",
        )
    } | {"counts": dict(status)}


def assess_pool(
    b: Brief, rows: list[dict], scope: dict, fits: dict, mode: checks.Policy = "effects"
):
    """Audit fitted records for any supported task outside the archived suite."""
    data = integrate.Data.prepare(b, rows)
    hard, extras, covered = bind(scope, b)
    probes = {a for a, _, _ in hard} | set(extras)
    pool = []
    evidence = {}
    for key, record in sorted(fits.items()):
        m, cost = assemble(b, rows, data, record, probes)
        candidate, opts = grade(b, scope, m, key, record["result"]["loss"], cost, mode)
        pool.append(candidate)
        evidence[key] = {"obligations": candidate.findings, "optional": opts}
    return {"selection": select(pool, covered), "models": evidence}
