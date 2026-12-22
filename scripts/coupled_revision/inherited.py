"""Preserve the contracts of the inherited mathematical representations.

Adapters may inspect representation tags and declarations. They receive no
benchmark ID, score, fitted residual or target names chosen by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import casadi as ca
import numpy as np

from scripts.closed_response import audit as transport
from scripts.orion_unified import integrated
from scripts.phase_c_run import realize
from scripts.shape_screen import flow


@dataclass(frozen=True)
class Contract:
    neutral: bool = False
    fixed_decay: bool = False
    stores: tuple[int, ...] = ()
    transport_payload: dict | None = None


def _exclude(port, values):
    return replace(port, sources=tuple(v for v in port.sources if v not in values))


def _coupled(law):
    """Insert the first rate correction before all uses of that derivative.

    In the registered normalized graph the second control is subtracted once
    from the first rate, which then feeds the downstream rising-rate function.
    Use this existing inlet for a signed increment. Keep the actual control
    unchanged as an argument and exclude it from adjustable source lists.
    """
    core = law.core
    x, u, p, e = [ca.SX.sym(k, core.size1_in(i)) for i, k in enumerate("xupe")]
    n = x.numel()
    loss = law.levels[n + 1]
    sites = [_exclude(port, [loss]) for port in law.ports]
    pos = next(i for i, q in enumerate(sites) if q.name == law.levels[0])
    # The return stock and external outflow have fixed roles in the balance.
    sites[pos] = _exclude(sites[pos], [law.levels[2]])
    if sites[pos].mode != "rate":
        raise ValueError("Expected additive upstream rate")
    f, _, levels = core(x, u, p, e)
    if not ca.simplify(ca.jacobian(f[0], u)[1] + 1.0).is_zero():
        raise ValueError("Unexpected loss convention")
    controls = ca.SX(u)
    controls[1] -= e[pos]
    extra = ca.SX(e)
    extra[pos] = 0.0
    rate, y, _ = core(x, controls, p, extra)
    adapted = ca.Function("coupled", [x, u, p, e], [rate, y, levels])
    return replace(law, ports=sites, core=adapted)


def bind(record, law) -> tuple[flow.Law, Contract]:
    payload = record["model"]
    if "variables" in record["equations"]:
        raw = integrated.extract(record["method"], payload)
        evidence = raw["spec"]["evidence"]
        aliases = record["equations"]["symbols"]
        protected = {
            aliases.get(k, k): v for k, v in evidence.get("offsets", {}).items()
        }
        sites = [_exclude(port, [protected.get(port.name)]) for port in law.ports]
        stored = set(evidence.get("transfer") or [])
        if evidence.get("external_outlet"):
            stored.add(evidence["external_outlet"])
        stores = tuple(sorted(law.levels.index(aliases.get(k, k)) for k in stored))
        return replace(law, ports=sites), Contract(stores=stores)
    if record["method"] == realize.LOOP and payload["feedback"] is None:
        # One-way readouts may carry a training-identified decay certificate.
        # Preserve the slope of every such readout, even without its receipt.
        target = law.levels[law.core.size1_in(0) - 1]
        sites = [_exclude(port, [target]) for port in law.ports]
        return replace(
            law, ports=sites, free=[i for i in law.free if i != 1]
        ), Contract(fixed_decay=True)
    if record["method"] == realize.GAIN:
        return _coupled(law), Contract(neutral=True, transport_payload=payload)
    if record["method"] == "balance":
        # Changing one side of an exchange or stock depletion independently
        # would invalidate its cancellation. The whole tied flux stays intact.
        sites = [
            _exclude(p, law.levels[1:3]) if p.mode == "rate" else replace(p, sources=())
            for p in law.ports
        ]
        return replace(law, ports=sites), Contract()
    return law, Contract()


def verify(contract: Contract, core, point) -> dict:
    """Audit local stability of the edited field, including all hidden states."""
    if not (contract.neutral or contract.fixed_decay):
        return {"eligible": True}
    x, u = [ca.SX.sym(k, core.size1_in(i)) for i, k in enumerate("xu")]
    f = core(x, u, ca.SX(point), ca.SX.zeros(core.size1_in(3)))[0]
    jac = ca.jacobian(f, x)
    result = {"eligible": True}
    if contract.fixed_decay:
        g = jac[:, -1]
        diff = ca.simplify(g[-1] + point[1])
        ok = g[:-1].is_zero() and diff.is_zero()
        result.update(eligible=bool(ok), preserved_decay=bool(ok))
    if contract.neutral:
        at_zero = ca.Function("neutral", [x, u], [f, jac, ca.jacobian(f[0], u)[1]])
        field, j, loss = at_zero(ca.DM.zeros(x.numel()), ca.DM.zeros(u.numel()))
        if not np.isfinite(j.full()).all() or not np.isfinite(field.full()).all():
            return {"eligible": False, "reason": "unresolved equilibrium"}
        peak = float(np.max(np.linalg.eigvals(j.full()).real))
        gap = float(np.max(np.abs(field.full())))
        result.update(
            eligible=bool(gap < 1e-10 and peak < 0.0 and float(loss) == -1.0),
            rest_error=gap,
            abscissa=peak,
            loss_slope=float(loss),
        )
        if contract.transport_payload:
            payload = contract.transport_payload
            g = payload["model"]["graph"]
            names = [r[0] for r in transport.dyn.names(g)]
            p = dict(zip(names, point[: len(names)], strict=True))
            fixed = transport.check(
                payload["contract"], {"graph": g, "coefficients": p}
            )
            original = transport.signature(g, payload["model"]["coefficients"])
            changed = transport.signature(g, p)
            preserved = original.support(frozenset(g["targets"])) <= changed.support(
                frozenset(g["targets"])
            )
            result.update(
                core_passed=bool(fixed["eligible"]), support_retained=bool(preserved)
            )
            result["eligible"] = bool(
                result["eligible"] and fixed["eligible"] and preserved
            )
    return result
