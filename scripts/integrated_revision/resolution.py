"""Fixed-coefficient precision sensitivity with identical original observation sites.

An indication of mesh error is not authority to change either the inputs or
the parameters. Insert knots on the same linear segments and keep the original
scales, weights, time unit, measured sites and coefficient box.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts.feedback_paths import fit, graph, integrate
from scripts.function_revision import optimize
from scripts.graph_release import locks
from scripts.independent_verifier.training import Training
from scripts.joint_fitting import recovery
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed

FACTORS = (1, 2, 4)


def schedule(q: dict, factor: int) -> dict:
    if type(factor) is not int or factor not in FACTORS:
        raise ValueError("Unregistered mesh")
    if q.keys() != {"initial", "time", "inputs", "auxiliaries", "covariates"}:
        raise ValueError("Use schedule and measured starts only")
    if factor == 1:
        return q
    t = np.asarray(q["time"], float)
    levels = np.arange(factor) / factor
    finer = np.r_[(t[:-1, None] + np.diff(t)[:, None] * levels).ravel(), t[-1]]
    if not np.isfinite(finer).all() or np.any(np.diff(finer) <= 0):
        raise ArithmeticError("No representable refinement")
    return (
        q
        | {"time": finer.tolist()}
        | {
            kind: {name: np.interp(finer, t, x).tolist() for name, x in q[kind].items()}
            for kind in ("inputs", "auxiliaries")
        }
    )


def subdivide(t: Training, factor: int) -> Training:
    """Padded targets are masked placeholders, never ODE predictors or outcomes."""
    if not t.measured.all() or t.noisy:
        raise ValueError("Expected complete clean inputs")
    questions = [schedule(integrate.inputs(row), factor) for row in t.rows]
    if factor == 1:
        return t
    mesh = integrate.Mesh.build(t.brief, t.data.info, questions)
    mask = np.arange(len(mesh.batch.delta)) % factor == factor - 1
    if not np.array_equal(mesh.batch.sizes, t.data.mesh.batch.sizes * factor):
        raise ValueError("Refinement changed the schedule")
    rows = []
    for row, q in zip(t.rows, questions, strict=True):
        values = {
            k: np.r_[np.repeat(v[:-1], factor), v[-1]].tolist()
            for k, v in row["targets"].items()
        }
        rows.append(
            row | {k: v for k, v in q.items() if k != "initial"} | {"targets": values}
        )
    reference = np.repeat(t.data.prior, factor, axis=1)
    reference[:, mask] = t.data.reference
    d = replace(
        t.data,
        mesh=mesh,
        reference=reference,
        prior=np.repeat(t.data.prior, factor, axis=1),
    )
    return replace(t, rows=rows, measured=mask, data=d)


def check(field, mesh, theta, factor):
    """Require agreement both on the dense grid and on the original samples."""
    x, stats = fit.check(field, mesh, theta)
    if factor == 1 or stats["issues"]:
        return x, stats
    coarse, _ = integrate.Integrator(field, mesh, integrate.CHECK).run(theta)
    delta = (x - coarse)[: len(mesh.unit), factor - 1 :: factor] * mesh.weight[:, None]
    rms = float(np.sqrt(np.mean(delta**2)))
    worst = float(np.max(abs(delta)))
    stats.update(sample_rms=rms, sample_max=worst)
    if not np.isfinite(rms + worst) or rms > 1e-3 or worst > 1e-2:
        stats["issues"] = ["mesh discrepancy"]
    return x, stats


def at(t: Training, seed: Seed, factor: int) -> dict:
    """An unqualified fit has no loss credit, even after mesh refinement."""
    field = models.build(t.brief, seed.model, seed.addition)
    theta = models.allowed(t, field, seed.theta, seed.addition is not None)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        if factor == 1:
            return recovery.assess(t.brief, t.data, field, theta)
        fine = subdivide(t, factor)
        mesh = fine.data.mesh
        x, stats = check(field, mesh, theta, factor)
        outcome = {"theta": theta.tolist(), "factor": factor, **stats}
        if stats["issues"]:
            return outcome
        edge = fit.edge_profile(field, mesh, x, theta)
        net = {(e["source"], e["target"]) for e in edge if e["active"]}
        missing = graph.missing(t.brief, field.model.z, net)
        return (
            outcome
            | fine.loss(x[: len(mesh.unit)])
            | {"issues": missing, "edges": edge}
        )


def simulate(t: Training, seed: Seed, factor: int) -> dict:
    try:
        return at(t, seed, factor)
    except optimize.FAILURES as exc:
        return {"theta": list(seed.theta), "issues": [type(exc).__name__]}


def refine(t: Training, seed: Seed, first: dict) -> list[dict]:
    """Resolve only a pure discrepancy, never an earlier domain violation."""
    if first["theta"] != list(seed.theta) or first.get("factor", 1) != 1:
        raise ValueError("Changed coefficients or mesh")
    checks = [first]
    for factor in FACTORS[1:]:
        if checks[-1]["issues"] != ["mesh discrepancy"]:
            break
        checks.append(simulate(t, seed, factor))
    return checks


def review(problem, seed: Seed, result: dict):
    """No temporal or interval claim is silently remapped to another grid."""
    factor = result.get("factor", 1)
    if factor == 1:
        return models.review(problem, seed.model, seed.addition, result)
    c = problem.context
    if (
        c.limits
        or seed.addition
        or any(
            q.kind == "opposing_recovery"
            for line in c.program.lines
            for q in line.claims
        )
    ):
        raise ValueError("No refined certificate for this review type")
    if result != at(problem.data, seed, factor) or result["issues"]:
        raise ValueError("Changed refined result")
    # Sparse review checks the measured loss, dense net edges and re-integrated
    # mechanism interventions. Do not grant credit by copying the old checks.
    finer = replace(problem, data=subdivide(problem.data, factor))
    return locks.plain(models.review(finer, seed.model, None, result))


def values(t, seed: Seed, factor=1) -> np.ndarray:
    """Open-loop predicted endpoints on the original fitting grid in model units."""
    fine = subdivide(t, factor)
    f = models.build(t.brief, seed.model, seed.addition)
    theta = models.allowed(t, f, seed.theta, seed.addition is not None)
    x, issues = check(f, fine.data.mesh, theta, factor)
    if issues["issues"]:
        raise ArithmeticError("Invalid replay curve")
    return x[: len(t.brief.y), fine.measured]
