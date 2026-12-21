"""Convert both supported ODE fitting interfaces to the same evidence panel."""

from __future__ import annotations

import numpy as np

from autoformalism.research.fit_recovery_search import _tangent
from scripts.curve_families import information, parents, tangent
from scripts.shape_screen import diagnose, flow

from .evidence import Panel, powers


def terminal(box: dict) -> Panel:
    """Use the exact parent solver and adjustable gains of the scalar fitter."""
    case = box["case"]
    e = parents.engine(case, case["spec"])
    _, err, _, post, w = information._layout(e, box)
    free = [k for k, on in zip(e.keys, e.free, strict=True) if on]
    index = [free.index(k) for k in tangent.gains(e)]
    gains = _tangent(e)(e.start)[0][post][:, index]
    target = case["target"]
    stages = tangent.stages(e, sorted(e.graph["sources"][target]))
    sim = e.model.run(e.records, e.start)
    names = tuple(sorted(box["slots"]))
    levels, formulas = [], []
    for name in names:
        slot = box["slots"][name]
        if name in e.model.states:
            vals = [x[e.model.states.index(name), 1:] for _, x in sim]
        else:
            vals = [rec[1][1][e.model.forcings.index(name), 1:] for rec in e.records]
        levels.append(np.tanh((np.concatenate(vals) - slot["center"]) / slot["scale"]))
    for term in powers(len(names)):
        formulas.append("*".join(f"({box['slots'][names[i]]['text']})" for i in term))
    columns = np.column_stack(
        [stages.columns(formulas[i : i + 32]) for i in range(0, len(formulas), 32)]
    )
    return Panel(
        names,
        np.column_stack(levels),
        tuple(len(v.time) - 1 for v in e.rows),
        1,
        w * err[post],
        w[:, None] * gains / e.scale[0],
        w[:, None] * columns / e.scale[0],
    )


def _amend(law: flow.Law, index: int, keys: list[str], scales: dict, terms: tuple):
    """One gain per polynomial, with the parent's own parameters held fixed."""
    import casadi as ca

    core = law.core
    x, u = [ca.SX.sym(k, core.size1_in(i)) for i, k in enumerate(("state", "signal"))]
    eta = ca.SX.zeros(len(law.ports))
    point = ca.SX(law.point)
    levels = core(x, u, point, eta)[2]
    coords = [
        ca.tanh((levels[law.levels.index(k)] - scales[k][0]) / scales[k][1])
        for k in keys
    ]
    gains = ca.SX.sym("extra", len(terms))
    for j, term in enumerate(terms):
        contribution = gains[j]
        for i in term:
            contribution *= coords[i]
        eta[index] += contribution
    rhs, y, _ = core(x, u, point, eta)
    amended = ca.Function(
        "trial", [x, u, gains, ca.SX.sym("blank", 0)], [rhs, y, levels]
    )
    return flow.Law(
        amended,
        law.levels,
        law.targets,
        [],
        np.zeros(len(terms)),
        list(range(len(terms))),
        law.schedules,
    )


def coupled(
    law: flow.Law,
    index: int,
    parts: int,
    observed: list[np.ndarray],
    scale: np.ndarray,
    aliases: dict[str, str],
) -> Panel:
    """Propagate through every output with the same fixed-gain rule as coupled fits."""
    if law.ports[index].mode not in ("rate", "additive"):
        raise ValueError("Only additive rate changes are supported")
    base, levels, _ = flow.simulate(law, parts, theta=np.zeros(len(law.free)))
    if any(a.shape != b.shape for a, b in zip(observed, base, strict=True)):
        raise ValueError("Unaligned observations")
    if scale.shape != (len(law.targets),) or not np.all(scale > 0):
        raise ValueError("Expected positive target scales")
    mapping = {v: k for k, v in aliases.items()}
    if len(mapping) != len(aliases):
        raise ValueError("Ambiguous aliases")
    scales = flow.slots(law, levels)
    keys = sorted(
        [key for key in law.ports[index].sources if key in scales],
        key=lambda k: mapping.get(k, k),
    )
    names = tuple(mapping.get(k, k) for k in keys)
    if not names:
        raise ValueError("No varying source")
    data = np.vstack([a[1:] for a in levels])
    coords = np.column_stack(
        [
            np.tanh((data[:, law.levels.index(k)] - scales[k][0]) / scales[k][1])
            for k in keys
        ]
    )
    options = powers(len(keys))
    cols = []
    for pos in range(0, len(options), 32):
        candidate = _amend(law, index, keys, scales, options[pos : pos + 32])
        values, jac, _, _ = flow.sensitivities(candidate, parts)
        if diagnose.gap(values, base, scale) > 1e-8:
            raise ValueError("Zero probe changed the parent")
        cols.append(diagnose._weight(jac, scale))
    errors = [(v - q)[:, :, None] for v, q in zip(observed, base, strict=True)]
    size = tuple((len(a) - 1) * len(scale) for a in observed)
    w = 1 / np.sqrt(len(size))
    return Panel(
        names,
        coords,
        size,
        len(scale),
        w * diagnose._weight(errors, scale).ravel(),
        np.empty((sum(size), 0)),
        w * np.column_stack(cols),
    )
