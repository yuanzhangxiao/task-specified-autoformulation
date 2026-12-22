"""Map the argument screen to rates with upstream states and scalar feedback."""

from __future__ import annotations

import numpy as np

from autoformalism.research.fit_recovery_search import _tangent
from scripts.curve_families import parents, tangent
from scripts.open_expansion import formula

from . import operations, screen


def propagation(stages: tangent.Grid) -> tuple[np.ndarray, np.ndarray]:
    """Collapse RK4 substeps to the derivative for an entire observed interval."""
    a = stages.a.reshape(-1, stages.parts)
    b = stages.b.reshape(len(a), stages.parts, 4)
    later = np.ones_like(a)
    for j in range(stages.parts - 2, -1, -1):
        later[:, j] = later[:, j + 1] * a[:, j + 1]
    return a.prod(axis=1), (later[:, :, None] * b).reshape(len(a), -1)


def bank(box: dict, pair: tuple[str, str], cap: int = 32) -> screen.Bank:
    """Difference the parent residual and gain sensitivities within events.

    For an additive probe g the scalar sensitivity evolves as
    d[i+1] = A[i]*d[i] + B[i] @ g(stage levels). Discard the propagated part
    of each data residual with the same difference. All probe inputs are
    simulated by the parent or externally supplied.
    """
    case = box["case"]
    e = parents.engine(case, case["spec"])
    if not set(pair) <= box["slots"].keys() or cap < 1:
        raise ValueError("No eligible input pair")
    stages = tangent.stages(e, list(pair))
    a, b = propagation(stages)
    simulation = e.model.run(e.records, e.start)
    outputs = np.concatenate([v[0] for v, _ in simulation])
    residual = e.obs[0] - outputs
    free = [k for k, flag in zip(e.keys, e.free, strict=True) if flag]
    adjust = [free.index(k) for k in tangent.gains(e)]
    gains = _tangent(e)(e.start)[0][:, adjust]
    values = np.column_stack([residual, gains])
    sizes = np.asarray(stages.sizes) // stages.parts
    starts = np.cumsum([0, *sizes[:-1]])
    ids, events, weights = [], [], []
    for i, (pos, n) in enumerate(zip(starts, sizes, strict=True)):
        length = min(n, cap)
        take = pos + np.linspace(0, n - 1, length).round().astype(int)
        ids.extend(take)
        events.extend(take + i)
        weights.extend(np.full(length, 1 / np.sqrt(len(sizes) * length)))
    ids, events = np.array(ids), np.array(events)
    innovation = values[events + 1] - a[ids, None] * values[events]
    kernel = b[ids]
    mass = kernel.sum(axis=1)
    if (kernel < 0).any() or not (mass > 0).all():
        raise ValueError("Unstable local integration weights")
    signs = innovation / mass[:, None]
    coords = {}
    for k, v in zip(pair, stages.levels.T, strict=True):
        loc = box["slots"][k]
        sample = v.reshape(len(a), -1)[ids].ravel()
        coords[k] = np.tanh((sample - loc["center"]) / loc["scale"])
    evidence = screen.Evidence.make(
        coords,
        signs[:, 0],
        np.column_stack([np.ones(len(signs)), signs[:, 1:]]),
        mass * weights,
        kernel / mass[:, None],
    )
    return screen.Bank.make(evidence, pair)


def best_probes(
    data: screen.Bank, op: str, arg: str
) -> list[tuple[float, list[float]]]:
    """Recover the ordered trial coefficients used for a nominated argument."""
    shape = formula.compile_form(operations.bind(op, "X"))
    matrix = data.trials[screen.TEMPLATES.index(arg)]
    choices = screen.grid(arg)
    candidates = []
    for c in screen.C_VALUES if shape.parameters else (0.0,):
        value, valid = screen._effects(shape.tree, matrix, c)
        if not valid.any():
            continue
        scores = data.data.scores(value[valid])
        for score, index in zip(scores, np.flatnonzero(valid), strict=True):
            if score >= 0:
                params = choices[index].tolist() + ([c] if shape.parameters else [])
                candidates.append((float(score), params))
    return sorted(
        candidates, key=lambda v: (-round(v[0], 12), np.linalg.norm(v[1]), v[1])
    )
