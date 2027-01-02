"""Reassess a single tied constant using the full realized field and training mesh."""

from __future__ import annotations

import casadi as ca
import numpy as np

from scripts.effect_verifier import checks, pipeline
from scripts.feedback_paths import audit, integrate
from scripts.feedback_paths import fit as rollout
from scripts.flow_verifier import actors, engine, verify
from scripts.function_revision import audit as observed
from scripts.function_revision import optimize
from scripts.graph_completion import offers, review
from scripts.graph_release import locks
from scripts.guarded_completion import diagnostic
from scripts.hypothesis_selection import evidence, policy
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import admit, features, fit
from scripts.joint_fitting import recovery
from scripts.mechanism_effects import directions, system
from scripts.mechanism_scope import admission
from scripts.robust_transfer import backup, menu
from scripts.verification_feedback import decisions

from . import derive


def activity(result):
    return {
        (r["source"], r["target"]): r["sign"] for r in result["edges"] if r["active"]
    }


def structural(problem, f, beta, x, result):
    """Retest every admitted statement, including the ordered mediated response."""
    t, ctx = problem.data, problem.context
    b, mesh = t.brief, t.data.mesh
    active = activity(result)
    profile = audit.Profile(
        f.model.z,
        f.model.edges,
        active,
        audit.shared_loss(b, f.model, beta, active),
        result["edges"],
    )
    safe = evidence.nonnegative(b, f.model, t.rows)
    actions = ()
    if atoms := observed._atoms(ctx):
        grid = mesh.batch
        # Field.rhs adds hidden preparation internally. The integrated hidden
        # coordinates are displacements and must begin at zero.
        starts = np.zeros((len(f.states), len(grid.sizes)))
        starts[: len(b.y)] = grid.initials
        state = ca.SX.sym("x", len(f.states))
        ports = ca.SX.sym("u", len(f.supplied))
        sys = system.System(
            b.y,
            b.u,
            state,
            ports,
            f.rhs(state, ports, beta),
            None,
            starts,
            grid.left,
            grid.right,
            grid.sizes,
            grid.delta,
            integrate.FINE,
        )
        region = directions.field_bounds(b, mesh, f.model, beta)
        effects, parts = pipeline._responses(sys, region, t.data, result["loss"])
        layer = checks.Model(profile, None, [], safe, {}, effects, parts)
        actions = tuple(checks.assess(layer, a, "required", "effects") for a in atoms)
    r = actors.Realization(
        profile,
        b.y,
        f.model,
        tuple(beta[: len(f.model.flows)].tolist()),
        frozenset(safe),
        actors.Activity.observed(f, mesh, x, beta),
    )
    m = verify.Fit(r, engine.checked_values(t, result, x), f, beta, actions)
    hard, optional = [admission.formal(b, profile)], []
    for line in ctx.program.lines:
        for q in line.claims:
            verdict = engine.refine(r, q, verify.positive(m, q, ctx, mesh))
            (optional if q.role == "optional" else hard).append(
                verify.apply_role(q, verdict) | {"citation": line.citation}
            )
    row = {
        "loss": result["loss"],
        "cost": list(f.model.cost),
        "optional": optional,
        "checks": hard,
        "pattern": policy.signature(profile, hard),
    }
    grade = decisions.candidate("trial", row).grade("protected")
    return locks.plain(
        row
        | {
            "grade": grade,
            "original_grade": grade,
            "coarse": None,
            "routes": [decisions.route(v) for v in hard],
            "limits": [
                "sampled_activity",
                "structural_scope_only",
                "one_derived_constant",
            ],
        }
    )


def magnitude(error):
    """Maximum and RMS in training standard deviations."""
    if not np.isfinite(error).all():
        raise ArithmeticError("Nonfinite common displacement")
    return {
        "max": float(abs(error).max(initial=0.0)),
        "rms": float(np.sqrt(np.mean(error**2))) if error.size else 0.0,
    }


def accepted(error):
    return error["max"] <= 0.01 and error["rms"] <= 0.001


def movement(t, cert, waves, old, new):
    """Check elapsed time in normalized units, including irregular measured grids."""
    idx = t.brief.y.index(cert["target"])
    times = (
        np.concatenate(
            [np.asarray(r["time"], float)[1:] - r["time"][0] for r in t.rows]
        )
        / t.data.info["duration"]
    )
    predicted = np.zeros_like(old)
    k = cert["decay"]
    predicted[idx] = -cert["offset"] / k * np.expm1(-k * times)
    delta = (new - old) * waves.weight
    return {
        "curve": magnitude(delta - predicted * waves.weight),
        "matched": magnitude(waves.project(delta)[delta.size :]),
    }


def attempt(problem, service):
    """Replay, prove, protect the full graph and every comparison, then package."""
    backup.verify(service)
    pt = service["selected"]
    if service["supported"] != menu.supported(problem, pt):
        raise ValueError("Different support")
    if not derive.scope(problem):
        return service, {"status": "outside_structural_scope"}
    t = problem.data
    try:
        f, beta, cert = derive.build(t, pt)
    except derive.Ineligible as exc:
        return service, {"status": str(exc)}
    # A change in the archived coefficients or their reading is a hard error.
    old = backup.authenticate(problem, pt)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return _qualify(problem, service, old, f, beta, cert)
        except optimize.FAILURES as exc:
            return service, {
                "status": "unresolved",
                "cause": type(exc).__name__,
                "detail": str(exc)[:250],
            }


def _qualify(problem, service, old, f, beta, cert):
    t = problem.data
    result = recovery.assess(t.brief, t.data, f, beta)
    if result["issues"]:
        return service, {
            "status": "failed_mesh_or_activity",
            "issues": result["issues"],
        }
    x, check = rollout.check(f, t.data.mesh, beta)
    if (
        check["issues"]
        or rollout.edge_profile(f, t.data.mesh, x, beta) != result["edges"]
    ):
        raise ArithmeticError("Unstable training replay")
    evidence = structural(problem, f, beta, x, result)
    y = x[: len(t.brief.y)]
    prior = fit.values(t, old)
    waves = features.Waves(Intervals(t))
    a = waves.report(t, prior)
    b = waves.report(t, y)
    errors = movement(t, cert, waves, prior, y)
    levels = diagnostic.losses(old["result"], result)
    point = locks.plain(
        {
            "source": "terminal",
            "slot": "derived-0",
            "model": offers.plain(f.model),
            "addition": None,
            "result": result,
            "boundary": cert,
            "review": evidence,
            "shape": b,
            "rejected": False,
            "admissible": True,
        }
    )
    issues = admit.shape_veto(a, b)
    issues.extend(k for k, row in levels.items() if row["violation"])
    issues.extend("displacement_" + k for k, v in errors.items() if not accepted(v))
    if activity(old["result"]) != activity(result):
        issues.append("active_sign_changed")
    if not backup.protects(old, point) or (
        service["supported"] and not menu.supported(problem, point)
    ):
        issues.append("binding_loss")
    # Even filtering the order of old backups is disallowed for this option.
    if any(
        not v["id"].startswith("invariant-") and not backup.protects(point, v["value"])
        for v in service["alternatives"]
    ):
        issues.append("reserve_incompatible")
    report = locks.plain(
        {
            "status": "declined" if issues else "certified",
            "issues": issues,
            "old_shape": a,
            "new_shape": b,
            "displacement_errors": errors,
            "levels": levels,
            "boundary": cert,
            "before_grade": old["review"]["grade"],
            "after_grade": evidence["grade"],
        }
    )
    if issues:
        return service, report
    output = review.package(problem, service, point)
    if output["alternatives"] != service["alternatives"]:
        raise ValueError("Changed prior reserve")
    derive.restore(t, output["selected"])
    return output, report
