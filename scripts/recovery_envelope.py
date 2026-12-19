"""Conditional mean and worst-event fitting inside a trusted forecast's error caps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import fit_protection
from autoformalism.staged_topology import content_hash
from scripts import conditional_coefficients, recovery_admission, scalar_recovery_terms
from scripts import recovery_search as search
from scripts.profile_recovery import Profile
from scripts.run_public_cstr_discovery import checkpoint


def worst(report):
    return max(float(np.mean(list(row.values()))) for row in report["events"].values())


def _system(design, regions):
    """A small Gram matrix per event suffices at every solver iteration."""
    matrices = []
    for region in regions:
        a = design[0, region.start + 1 : region.stop]
        matrices.append(a.T @ a / len(a))
    return np.asarray(matrices)


def solve(profile: Profile, reference: dict, index: int):
    """Keep rates fixed, solving a convex epigraph problem over response gains."""
    e = profile.e
    if len(e.names) != 1 or index not in (0, 1):
        raise ValueError("Expected a scalar response and two starts")
    point = e.spec["formula"]["parameters"]
    design = profile.design(point)
    unit = np.sqrt(max(1e-12, reference["nmse"]))
    mean = np.mean(_system(design, profile.slices), axis=0)
    eigen, q = np.linalg.eigh(mean[1:, 1:])
    if eigen[-1] <= 0:
        raise ArithmeticError("Degenerate response")
    ridge = 1e-8 * eigen[-1]
    transform = q / np.sqrt(np.maximum(eigen, 0) + ridge)
    # Coefficient displacement is measured in parent RMS response units.
    design[..., 0] /= unit
    design[..., 1:] = design[..., 1:] @ transform
    grams = _system(design, profile.slices)
    n = len(profile.names)
    caps = fit_protection.limits(reference)
    limits = np.array([caps["events"][r.trajectory_id][e.names[0]] for r in e.rows])
    limits = (limits + fit_protection.ROUND_OFF / 2) / unit**2
    norm = np.maximum(limits, 1e-5)

    def coordinates(x):
        return np.r_[1.0, x[:-1]]

    def loss(x):
        # Three parts mean and one part peak event MSE, with a ridge on gains.
        z = coordinates(x)
        a = grams.mean(axis=0)
        movement = transform @ x[:-1]
        return (
            float(0.75 * (z @ a @ z + ridge * (movement @ movement)) + 0.25 * x[-1]),
            np.r_[1.5 * ((a @ z)[1:] + ridge * transform.T @ movement), 0.25],
        )

    def constraints(x):
        z = coordinates(x)
        errors = z @ (grams @ z).T
        return np.r_[(limits - errors) / norm, x[-1] - errors]

    def jac(x):
        d = -2 * (grams @ coordinates(x))[:, 1:]
        return np.vstack(
            (np.c_[d / norm[:, None], np.zeros(len(d))], np.c_[d, np.ones(len(d))])
        )

    def params(x):
        vector = e.vector(point)
        vector[profile.ids] += unit * transform @ x[:-1]
        return dict(zip(e.keys, vector.tolist(), strict=True))

    z = np.zeros(n) if not index else 0.1 * np.cos(np.arange(n)) / np.sqrt(n)
    initial = np.r_[z, 1.0 + max(limits)]
    result = minimize(
        loss,
        initial,
        jac=True,
        method="SLSQP",
        constraints={"type": "ineq", "fun": constraints, "jac": jac},
        options={"ftol": 1e-10, "maxiter": 300},
    )
    if not result.success or min(constraints(result.x)) < -1e-7:
        raise ArithmeticError(f"Unconfirmed event projection: {result.message}")
    p = params(result.x)
    predictions = unit * design @ coordinates(result.x)
    if not np.allclose(profile.error(e.vector(p)), predictions, atol=2e-8, rtol=1e-7):
        raise ArithmeticError("Projection disagrees with direct replay")
    return {
        "initial": params(initial),
        "parameters": p,
        "calls": profile.calls,
        "evaluations": int(result.nfev),
        "objective": float(result.fun),
        "stop": result.message,
        "success": True,
        "conditional_on": sorted(set(e.keys) - set(profile.names)),
    }


def _safe(e, reference, i):
    try:
        return solve(Profile(e), reference, i)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc)}


def run(path: Path, pin: str, packet: dict, name: str, spec: dict):
    c, t, ref = packet["contract"], packet["train"], packet["report"]
    reasons, proof = recovery_admission.screen(c, spec, t)
    if reasons:
        return {"reasons": reasons}
    e = search.checks._engine(c, spec, t, 100, 4)
    if not conditional_coefficients.choose(
        spec, [k for k, f in zip(e.keys, e.free, strict=True) if f]
    ):
        return {"reasons": ["no affine block"]}
    shots = [
        checkpoint(
            path, f"terminal-{i}", content_hash([pin, i]), lambda i=i: _safe(e, ref, i)
        )
        for i in (0, 1)
    ]
    e.set_resolution(8)
    attempts = [recovery_admission.attempt(e, x, i, ref) for i, x in enumerate(shots)]
    sealed_write(
        path / "attempts.json", {"pin": pin, "spec": spec, "attempts": attempts}
    )
    result = recovery_admission.confirm(e, attempts, proof, pin, name)
    if "model" in result:
        result["worst"] = worst(attempts[result["selected"]]["report"])
    return result


def recover(root: Path, packet: dict, stage: str, *, control_only: bool = False):
    """Keep the previously selected warning model available at every step."""
    if packet["route"] != "warning" or len(packet["contract"]["targets"]) != 1:
        return {}
    spec = packet["spec"]
    parent = spec | {
        "formula": spec["formula"] | {"parameters": packet["fit"]["parameters"]}
    }
    variants = (
        []
        if control_only
        else scalar_recovery_terms.alternatives(
            packet["contract"], parent, packet["train"]
        )
    )
    arms = {}
    for name, child in [("original", parent), *variants]:
        key = content_hash([stage, packet["packet_sha256"], name, child])
        path = root / packet["label"] / name
        arms[name] = checkpoint(
            path,
            "decision",
            key,
            lambda path=path, key=key, name=name, child=child: run(
                path, key, packet, name, child
            ),
        )
    return arms
