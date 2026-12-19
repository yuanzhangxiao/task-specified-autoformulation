"""Counterfactual replay of a frozen equation, with and without its mediators.

Each probe changes one source. A measured source is driven away from its own
simulated path, never replaced with later measurements. The blocked response
keeps the designated mediators on their original paths. These are witnesses
within fitted equations. They make no claim about real-world causal effects.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from . import basis, flow_solve, portable
from .flow_terms import Atom
from .guard_replay import FAILURES, domains, validate

POLICY = {
    "contexts": 4,
    "fraction": 0.5,
    "min_response": 1e-7,
    "resolution_factor": 16.0,
    "reference_agreement": 0.002,
    "levels": (1, 2),
}


@dataclass(frozen=True)
class Probe:
    source: str
    target: str
    kind: str


def _fixed(model: dict, event: dict, p: Probe, level: float, stride: int) -> np.ndarray:
    """Evaluate reference, intervention and frozen-mode readouts on the same grid."""
    c, info = model["contract"], model["settings"]
    limits = domains("portable", model)
    ref = basis.grid(event, c, stride)
    basis.solve(ref, model["equations"], info, c)
    u = p.source
    fraction = POLICY["fraction"]
    changed = dict(event)
    for role in ("inputs", "auxiliaries", "covariates"):
        if u not in event[role]:
            continue
        a = np.asarray(event[role][u], float)
        if role == "covariates":
            v = float(a + fraction * (level - a))
        else:
            w = a.copy()
            w[1:] += fraction * (level - a[1:])
            v = w.tolist()
        changed[role] = event[role] | {u: v}
    mesh = basis.grid(changed, c, stride)
    bypass = basis.grid(changed, c, stride)
    # Fixed response modes are additive readout terms. Clamping each mode
    # is equivalent to replaying its entire drive from the reference world.
    for eq in model["equations"]:
        y = eq["output"]
        if y == u:
            f = np.minimum(np.arange(len(mesh.time)) / stride, 1.0) * fraction
            v = ref.signals[u] + f * (level - ref.signals[u])
            mesh.signals[u] = bypass.signals[u] = v
        else:
            basis.solve(mesh, [eq], info, c)
            terms = [basis.Term.parse(key) for key in eq["terms"]]
            direct = [t.rate < 0 for t in terms]
            columns = basis.matrix(bypass, terms, info)
            columns[:, np.logical_not(direct)] = basis.matrix(
                ref, [t for t in terms if t.rate >= 0], info
            )
            bypass.signals[y] = bypass.starts[y] + columns @ eq["gains"]
        for world in (ref, mesh, bypass):
            validate(world.signals[y], limits[y])
    return (
        np.stack([q.signals[p.target][stride::stride] for q in (ref, mesh, bypass)])
        / info["scale"][p.target]
    )


def intermediates(model: dict) -> dict[str, int]:
    """Map feed-forward hidden states to the CasADi state order.

    A lag of an output feeding only its own equation represents feedback.
    It cannot fulfill an obligation to transmit an input through hidden dynamics.
    """
    positions = {}
    index = len(model["contract"]["targets"])
    for eq in model["equations"]:
        y = eq["output"]
        for j, term in enumerate(eq["terms"]):
            atom = Atom.parse(term["atom"])
            for k in range(atom.depth):
                if y not in atom.names:
                    positions[f"af_{y}_{j}_{k}"] = index
                index += 1
    return positions


def _coupled_step(model: dict, p: Probe, params: np.ndarray) -> ca.Function:
    """RK4 over three replicas, matching the reference drift for clamped states."""
    names = model["contract"]["targets"]
    external = model["settings"]["external"]
    rhs = flow_solve._rhs(model["equations"], model["settings"], len(params))
    n = rhs.size1_in(0)
    x = ca.SX.sym("replicas", 3 * n)
    u = ca.SX.sym("signals", len(external) + 2)
    par = ca.SX.sym("parameters", len(params))
    base = rhs(x[:n], u[:-2], par)
    values = [base]
    for i in (1, 2):
        state = x[i * n : (i + 1) * n]
        signals = u[:-2]
        if p.source in names:
            j = names.index(p.source)
            state[j] = x[j] + u[-2] * (u[-1] - x[j])
        else:
            signals[external.index(p.source)] = u[-1]
        drift = rhs(state, signals, par)
        if p.source in names:
            j = names.index(p.source)
            drift[j] = base[j]
        if i == 2 and p.kind != "path":
            # Equal starts and identical derivatives hold mediating states
            # on their reference paths even within each RK step.
            for index in intermediates(model).values():
                drift[index] = base[index]
            if p.kind == "memory":
                for j, name in enumerate(names):
                    if name not in (p.source, p.target):
                        drift[j] = base[j]
        values.append(drift)
    joint = ca.Function("replica_rhs", [x, u, par], [ca.vertcat(*values)])
    return flow_solve._step(joint, 1, model["rule"] == "left", False)


def _flow(model: dict, event: dict, p: Probe, level: float, factor: int) -> np.ndarray:
    """Use the deployed event-specific step count, then double it independently."""
    c, info = model["contract"], model["settings"]
    data = flow_solve.batch(c, info, [event])
    steps = max(
        flow_solve.POLICY["verify"],
        int(np.ceil(info["max_rate"] * data.delta.max() * 2)),
    )
    if steps > 256:
        raise ArithmeticError("unverified_forecast_step")
    steps *= factor
    params = flow_solve.parameters(model["equations"], info)[0]
    step = _coupled_step(model, p, params)
    width = step.size1_in(0)
    n = width // 3
    left, right = data.left, data.right
    scale = info["scale"]
    signal = level / scale[p.source]
    weight = np.full(left.shape[1] + 1, POLICY["fraction"])
    if p.source not in c["covariates"]:
        weight[0] = 0.0
    if p.source in c["targets"]:
        replacement = np.full_like(weight, signal)
    else:
        i = info["external"].index(p.source)
        values = np.r_[left[i], right[i, -1]]
        replacement = values + weight * (signal - values)
    left = np.vstack((left, weight[:-1], replacement[:-1]))
    right = np.vstack((right, weight[1:], replacement[1:]))
    dt = np.repeat(data.delta / steps, steps)
    points = np.repeat(left, steps, axis=1)
    if model["rule"] == "linear":
        inc = np.repeat((right - left) / steps, steps, axis=1)
        points += inc * np.tile(np.arange(steps), len(data.delta))
        ends = points + inc
    else:
        ends = points
    initial = np.zeros(n)
    initial[: len(c["targets"])] = data.initials[:, 0]
    states, _ = step.mapaccum(len(dt))(
        np.tile(initial, 3), np.zeros(width), 0.0, dt[None, :], points, ends, params
    )
    states = np.asarray(states).reshape(3, n, -1)
    if not np.isfinite(states).all() or np.abs(states).max() > 1e6:
        raise ArithmeticError("unresolved_replica_integration")
    for j, (name, domain) in enumerate(domains("continuous", model).items()):
        validate(states[:, j, :] * scale[name], domain)
    return states[:, c["targets"].index(p.target), steps - 1 :: steps]


def _deltas(worlds: np.ndarray, mediated: bool) -> dict[str, np.ndarray]:
    out = {"net": worlds[1] - worlds[0]}
    if mediated:
        out["mediated"] = worlds[1] - worlds[2]
    return out


def _witness(
    model: dict, engine: str, event: dict, reference: dict, p: Probe, level: float
) -> dict | None:
    """Require a resolved post-initial effect in the same direction at two grids."""
    coarse, fine = [
        _fixed(model, event, p, level, portable.POLICY["verify"] * k)
        if engine == "portable"
        else _flow(model, event, p, level, k)
        for k in POLICY["levels"]
    ]
    expected = (
        np.asarray(reference[p.target][1:]) / model["settings"]["scale"][p.target]
    )
    if (
        np.max(np.abs(coarse[0] - expected)) > 1e-9
        or np.max(np.abs(fine[0] - expected)) > POLICY["reference_agreement"]
    ):
        return None
    signals = _deltas(fine, p.kind != "path")
    checks = _deltas(coarse, p.kind != "path")
    details = {}
    for kind, change in signals.items():
        j = int(np.argmax(np.abs(change)))
        amp = float(abs(change[j]))
        gap = float(np.max(np.abs(change - checks[kind])))
        if not np.isfinite([amp, gap]).all() or amp <= max(
            POLICY["min_response"], POLICY["resolution_factor"] * gap
        ):
            return None
        details[kind] = {
            "sample": j + 1,
            "normalized_change": float(change[j]),
            "max_mesh_difference": gap,
        }
    return details


def probe(
    model: dict, engine: str, p: Probe, events: list[dict], forecasts: list[dict]
) -> dict:
    """Seek one witness using only supplied signals and the model's own outputs."""

    def known(index):
        if p.source in model["contract"]["targets"]:
            return forecasts[index][p.source]
        for role in ("inputs", "auxiliaries", "covariates"):
            if p.source in events[index][role]:
                return events[index][role][p.source]
        raise ValueError("unknown_intervention_source")

    lo = min(float(np.min(known(i))) for i in range(len(events)))
    hi = max(float(np.max(known(i))) for i in range(len(events)))
    if not lo < hi:
        return {"status": "no_source_variation", "attempts": 0}
    attempts = errors = 0
    contexts = np.linspace(
        0, len(events) - 1, min(POLICY["contexts"], len(events)), dtype=int
    )
    for i in contexts:
        for label, level in (("low", lo), ("high", hi)):
            attempts += 1
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    witness = _witness(model, engine, events[i], forecasts[i], p, level)
            except FAILURES:
                errors += 1
                continue
            if witness is not None:
                return {
                    "status": "witnessed",
                    "context": int(i),
                    "toward": label,
                    "attempts": attempts,
                    "failed_replays": errors,
                    **witness,
                }
    return {
        "status": "response_unverified",
        "attempts": attempts,
        "failed_replays": errors,
    }
