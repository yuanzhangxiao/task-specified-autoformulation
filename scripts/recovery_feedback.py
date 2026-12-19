"""Training-only scalar state feedback with protected nonlinear replay."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import fit_protection
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.fit_recovery_search import _tangent
from autoformalism.staged_topology import content_hash
from scripts import conditional_coefficients, recovery_admission
from scripts.protected_response import _engine
from scripts.recovery_envelope import worst
from scripts.run_public_cstr_discovery import checkpoint


def alternatives(contract: dict, parent: dict, train: list[dict]):
    """Nest curvature of the current model state, never of observed future values."""
    rows = solver._rows(train, "train")
    if contract.get("mode") != "scalar" or len(contract["targets"]) != 1:
        return []
    (y,) = contract["targets"]
    g = parent["graph"]
    if (
        g["variable_types"].get(y) != "differential"
        or contract.get("directions")
        or contract.get("balance")
        or contract.get("removal")
        or parent["evidence"].get("transfer")
        or "feedback_extension" in parent["evidence"]
    ):
        return []

    def centered(name, curves):
        mean = float(np.median([v[0] for v in curves]))
        width = max(float(np.max(np.abs(np.asarray(v) - mean))) for v in curves)
        return f"tanh(({name}-({mean}))/({width}))" if 1e-10 < width < 1e12 else None

    x = centered(y, [r.targets[y] for r in rows])
    if x is None:
        return []
    prefix = "feedbackGain"
    names = (
        set(g["variable_types"])
        | set(parent["formula"]["parameters"])
        | set(rows[0].inputs)
        | set(rows[0].auxiliaries)
        | set(rows[0].covariates)
    )
    while any(n.startswith(prefix) for n in names):
        prefix += "Z"
    terms = [f"{x}**2", f"{x}**3"]
    inputs = sorted(set(contract["external_inputs"]) & set(g["sources"][y]))
    cross = [
        f"{x}*{u}" for k in inputs if (u := centered(k, [r.inputs[k] for r in rows]))
    ]
    arms = []
    for label, columns in [
        ("feedback-state", terms),
        ("feedback-cross", terms + cross),
    ]:
        if arms and not cross:
            break
        child = deepcopy(parent)
        f = child["formula"]
        keys = []
        for i, column in enumerate(columns):
            key = f"{prefix}{i}"
            f["equations"][y] = f"({f['equations'][y]})+{key}*({column})"
            f["parameters"][key] = 0.0
            keys.append(key)
        child["graph"]["sources"][y] = sorted(set(g["sources"][y]) | {y})
        child["formula"] = solver.validate_formula(child["graph"], f)
        child["evidence"]["feedback_extension"] = {"keys": keys, "target": y}
        child.pop("initial_nmse", None)
        arms.append((label, child))
    return arms


def _solve(e, reference, index, keys):
    """Optimize bounded changes to parent gains with full nonlinear sensitivities."""
    tangent = _tangent(e)
    free = [k for k, b in zip(e.keys, e.free, strict=True) if b]
    ids = [free.index(k) for k in keys if k in free]
    positions = [e.keys.index(free[i]) for i in ids]
    x = e.vector(e.spec["formula"]["parameters"])
    count = [len(r.time) for r in e.rows]
    slices = [
        slice(int(end - n + 1), int(end))
        for end, n in zip(np.cumsum(count), count, strict=True)
    ]
    scale = e.scale[0] * np.sqrt(max(1e-10, reference["nmse"]))

    def slopes(p):
        return tangent(p)[0][:, ids] / scale

    initial = slopes(x)
    d = np.vstack([initial[s] / np.sqrt(len(slices) * len(initial[s])) for s in slices])
    _, singular, q = np.linalg.svd(d, full_matrices=False)
    if not len(singular) or singular[0] <= 0:
        raise ArithmeticError("No response to active gains")
    transform = q.T / np.hypot(singular, 1e-4 * singular[0])

    def vector(z):
        p = x.copy()
        p[positions] += transform @ z
        return p

    def parameters(z):
        return dict(zip(e.keys, vector(z).tolist(), strict=True))

    caps = (
        fit_protection.search_caps(e, reference)[: len(slices)]
        * (e.scale[0] / scale) ** 2
    )
    # Reserve a small margin for the independently doubled replay grid.
    caps *= 0.998
    divisor = np.maximum(caps, 1e-6)
    calls = 0
    cached = None

    def scores(z):
        nonlocal calls, cached
        if cached is None or not np.array_equal(cached[0], z):
            if calls >= 100:
                raise ArithmeticError("Feedback budget exhausted")
            calls += 1
            p = vector(z)
            error = (
                np.concatenate([a[0] for a, _ in e.model.run(e.records, p)]) - e.obs[0]
            ) / scale
            sensitivity = slopes(p) @ transform
            values = np.array([np.mean(error[s] ** 2) for s in slices])
            jac = np.stack(
                [2 * error[s] @ sensitivity[s] / len(error[s]) for s in slices]
            )
            if not np.isfinite(values).all() or not np.isfinite(jac).all():
                raise ArithmeticError("Nonfinite feedback")
            cached = (z.copy(), values, jac)
        return cached[1:]

    def loss(z):
        values, jac = scores(z)
        norm = np.linalg.norm(values)
        return (
            0.75 * values.mean() + 0.25 * norm + 1e-4 * (z @ z),
            0.75 * jac.mean(axis=0)
            + 0.25 * (values @ jac) / max(norm, 1e-12)
            + 2e-4 * z,
        )

    start = index * 0.1 * np.cos(np.arange(len(singular))) / np.sqrt(len(singular))
    result = minimize(
        loss,
        start,
        jac=True,
        method="SLSQP",
        bounds=[(-2, 2)] * len(start),
        constraints={
            "type": "ineq",
            "fun": lambda z: (caps - scores(z)[0]) / divisor,
            "jac": lambda z: -scores(z)[1] / divisor[:, None],
        },
        options={"ftol": 1e-9, "maxiter": 70},
    )
    if not result.success:
        raise ArithmeticError(f"Unconfirmed feedback: {result.message}")
    return {
        "parameters": parameters(result.x),
        "initial": parameters(start),
        "calls": calls,
        "objective": float(result.fun),
        "success": True,
        "stop": result.message,
        "conditional_on": sorted(set(e.keys) - set(keys)),
    }


def _run(path, pin, packet, name, child):
    c, t, ref = packet["contract"], packet["train"], packet["report"]
    reasons, proof = recovery_admission.screen(c, child, t)
    if reasons:
        return {"reasons": reasons}
    e = _engine(c, child, t, 100, 4)
    parent = packet["spec"]
    gains = conditional_coefficients.choose(
        parent, list(parent["formula"]["parameters"])
    )
    keys = gains + child["evidence"]["feedback_extension"]["keys"]

    def solve(i):
        try:
            return _solve(e, ref, i, keys)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            return {"failure": str(exc)}

    shots = [
        checkpoint(path, f"terminal-{i}", content_hash([pin, i]), lambda i=i: solve(i))
        for i in (0, 1)
    ]
    e.set_resolution(8)
    attempts = [recovery_admission.attempt(e, x, i, ref) for i, x in enumerate(shots)]
    sealed_write(
        path / "attempts.json", {"pin": pin, "spec": child, "attempts": attempts}
    )
    result = recovery_admission.confirm(e, attempts, proof, pin, name)
    if "model" in result:
        result["worst"] = worst(attempts[result["selected"]]["report"])
    return result


def recover(root: Path, packet: dict, stage: str):
    """Revisit warned scalar fits alone. Keep the original as a control."""
    if packet["route"] != "warning":
        return {}
    spec = packet["spec"]
    parent = spec | {
        "formula": spec["formula"] | {"parameters": packet["fit"]["parameters"]}
    }
    arms = {}
    for name, child in alternatives(packet["contract"], parent, packet["train"]):
        key = content_hash([stage, packet["packet_sha256"], name, child])
        path = root / packet["label"] / name
        arms[name] = checkpoint(
            path,
            "decision",
            key,
            lambda path=path, key=key, name=name, child=child: _run(
                path, key, packet, name, child
            ),
        )
    return arms
