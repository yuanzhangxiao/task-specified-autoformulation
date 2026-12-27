"""Public, training-only verification for eligible typed equations.

The data, interpretation and model are explicit inputs. No archive, scientific
names, control answers, display code or task lookup is used to grade a model.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from scripts.effect_verifier import checks
from scripts.effect_verifier.language import Atom
from scripts.feedback_paths import audit, fit, graph, integrate
from scripts.hypothesis_selection import evidence, policy
from scripts.independent_verifier import measurement, observe, selection, training
from scripts.mechanism_effects import system
from scripts.mechanism_scope import admission
from scripts.process_evidence import coordinates, optimize

from . import actors, domains, language, quantities, readout, transfers, verify


def context(
    t: training.Training, reading: dict, errors: dict, limits=()
) -> verify.Context:
    """Use simultaneous cutoffs for one task. Each error family has its own bound."""
    program = language.compile_program(t.brief, reading)
    typed = tuple(quantities.Limit.read(x, t.brief.y) for x in limits)
    channels = {y for y in t.brief.y if measurement.noise(errors, t.brief.keys[y])}
    n = int(t.measured.sum()) * len(channels)
    pairs = {
        (q.source, q.target)
        for line in program.lines
        for q in line.claims
        if q.kind == "opposing_recovery" and q.target in channels
    }
    count = sum(
        p.count for source, _ in pairs for p in measurement.matched(t, source)[0]
    )
    return verify.Context.build(
        t, program, errors, measurement.critical(n), measurement.critical(count), typed
    )


def checked_values(t: training.Training, result: dict, x: np.ndarray) -> np.ndarray:
    """Never score padding used for ragged training clocks."""
    b, d = t.brief, t.data
    scores = t.loss(x[: len(b.y)])
    if "loss" not in result or any(
        not np.allclose(scores[k], result[k], rtol=1e-8, atol=1e-11)
        for k in ("loss", "per_target", "per_event")
        if k in result
    ):
        raise ValueError("Different training loss")
    names = b.task.names("targets")
    outputs = d.mesh.outputs(x, [integrate.inputs(e) for e in t.rows], names)
    sizes = d.mesh.batch.sizes + 1
    y = np.full((len(t.rows), len(names), int(max(sizes))), np.nan)
    for i, (row, size) in enumerate(zip(outputs, sizes, strict=True)):
        y[i, :, :size] = [row[n] for n in names]
    return y


def load_readout(t: training.Training, trial: dict) -> tuple[verify.Fit, tuple]:
    """Reconstruct the scalar integral observation family on the furnished clock."""
    b, d = t.brief, t.data
    link = coordinates.Link.restore(b, trial["option"]["readout"])
    result = trial["result"]
    theta = np.asarray(result["theta"], dtype=float)
    link.check(theta)
    row = optimize.audit_link(b, d, link, theta)
    if row["issues"] or result["issues"] or row["edges"] != result["edges"]:
        raise ValueError("Ineligible readout or changed active edges")
    x = optimize.trajectory(b, d, trial["option"], theta)
    a = {(e["source"], e["target"]): e["sign"] for e in row["edges"] if e["active"]}
    if set(a) != link.edges:
        raise ValueError("Inactive readout link")
    p = audit.Profile(("z1",), link.edges, a, None, row["edges"])
    r = actors.Realization(p, b.y, None, (), frozenset(), None, "level")
    return verify.Fit(r, checked_values(t, result, x), None, None, ()), link.cost


def restore(t: training.Training, trial: dict, ctx: verify.Context):
    """Recompute dependence and training errors before accepting a fitted object."""
    option = trial["option"]
    if ("model" in option) == ("readout" in option):
        raise ValueError("Expected one typed realization")
    if "readout" in option:
        return load_readout(t, trial)
    before, cost = observe.assemble(t, trial, set())
    atoms = set()
    for line in ctx.program.lines:
        for q in line.claims:
            kind = {"route_via": "upstream", "gain_via": "positive_relay"}.get(
                q.kind, q.kind
            )
            if kind in {"upstream", "positive_relay", "weakening"}:
                atoms.add(Atom(q.source, q.target, kind))
    actions = tuple(
        checks.assess(before, a, "required", "effects") for a in sorted(atoms)
    )
    b, mesh = t.brief, t.data.mesh
    model = graph.restore(b, option["model"])
    field = integrate.Field.build(b, model)
    result = trial["result"]
    theta = np.asarray(result["theta"], dtype=float)
    x, audit_result = fit.check(field, mesh, theta)
    if (
        audit_result["issues"]
        or fit.edge_profile(field, mesh, x, theta) != result["edges"]
    ):
        raise ValueError("Failed to verify the supplied fitted model")
    r = actors.Realization(
        before.profile,
        b.y,
        model,
        tuple(theta[: len(model.flows)].tolist()),
        frozenset(evidence.nonnegative(b, model, t.rows)),
        actors.Activity.observed(field, mesh, x, theta),
    )
    return verify.Fit(r, checked_values(t, result, x), field, theta, actions), cost


def refine(r: actors.Realization, q: language.Claim, finding: dict) -> dict:
    """Interpret the scoped claim before applying its modality."""
    if q.kind == "exclusive_production":
        certificate = domains.certified(r)
        return transfers.exclusive(domains.for_transfer(r, certificate), q) | {
            "whole_input": verify.driver_only(r, q),
            "domain_certificate": certificate,
        }
    if q.kind in language.CHAINS:
        return transfers.feedback(r, q, finding)
    return finding


def assess_one(t: training.Training, trial: dict, ctx: verify.Context):
    m, cost = restore(t, trial, ctx)
    sys = system.fitted(t.brief, t.data.mesh, trial)
    hard = [admission.formal(t.brief, m.r.profile)]
    optional = []
    for line in ctx.program.lines:
        for q in line.claims:
            if q.kind == "opposing_recovery":
                row = readout.attribute(t, m, q, ctx.steps[q], sys)
            elif q.kind == "exclusive_production":
                row = refine(m.r, q, {})
            else:
                evidence = verify.positive(m, q, ctx, t.data.mesh)
                row = refine(m.r, q, evidence)
            dest = optional if q.role == "optional" else hard
            dest.append(verify.apply_role(q, row) | {"citation": line.citation})
    for bound in ctx.limits:
        item = ctx.observations.verify(bound, m.predictions)
        dest = optional if item["role"] == "optional" else hard
        dest.append(item | {"citation": "quantitative"})
    return hard, optional, cost, m.r.profile


def assess(
    t: training.Training, trials: dict, reading: dict, law: dict, *, limits=()
) -> dict:
    """Compare admitted fits. Decline endorsement for an incomplete reading."""
    if not trials:
        raise ValueError("Need an admitted model")
    ctx = context(t, reading, law, limits)
    group, details = [], {}
    for key, trial in sorted(trials.items()):
        hard, opts, cost, p = assess_one(t, trial, ctx)
        c = policy.Candidate(
            key,
            trial["result"]["loss"],
            cost,
            policy.signature(p, hard),
            tuple(hard),
            (),
        )
        group.append(c)
        details[key] = {
            "checks": hard,
            "optional": opts,
            "grade": c.grade("protected"),
            "penalties": list(c.penalties("protected")),
            "covered": ctx.program.covered,
            "endorsable": ctx.program.covered and c.grade("protected") == "supported",
        }
    return {
        "program": asdict(ctx.program),
        "models": details,
        "selection": selection.recommend(group, ctx.program.covered),
    }
