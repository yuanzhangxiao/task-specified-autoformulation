"""Use the response to local changes as evidence for requesting families."""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from autoformalism.research.fit_recovery_search import _tangent
from scripts.curve_families import parents, tangent

from . import choice


def directions(x: list, magnitude=abs) -> tuple[list, list]:
    """For numeric or symbolic inputs. Hinge and cubic terms are diagnostic only."""
    simple = [*x, *(a * b for a, b in combinations_with_replacement(x, 2))]
    hinges = [
        (magnitude(a - k) + a - k - (abs(k) - k)) / 2
        for a in x
        for k in (-0.35, 0.0, 0.35)
    ]
    return simple, [*hinges, *(a * b**2 for a in x for b in x)]


def scalar(box: dict, parts: int = 4) -> dict:
    """Recover the exact local model used to rank the original single-output edits."""
    case = box["case"]
    e = parents.engine(case, case["spec"], parts)
    model = e.model
    (y,) = e.names
    design = tangent.stages(e, sorted(e.graph["sources"][y]))
    gains = tangent.gains(e)
    free = [k for k, on in zip(e.keys, e.free, strict=True) if on]
    old = _tangent(e)(e.start)[0][:, [free.index(k) for k in gains]]
    pred = np.concatenate([a[0] for a, _ in model.run(e.records, e.start)])
    sizes = tuple(len(r.time) - 1 for r in e.rows)
    w = np.concatenate(
        [np.r_[0.0, np.full(n, 1 / (e.scale[0] * np.sqrt(n)))] for n in sizes]
    )
    keep = w > 0
    panel = choice.Panel(
        (w * (e.obs[0] - pred))[keep], sizes, old[keep] * w[keep, None]
    )
    terms = []
    for k, slot in sorted(box["slots"].items()):
        levels = design.levels[:, design.drivers.index(k)].reshape(-1, 4)
        terms.append(np.tanh((levels - slot["center"]) / slot["scale"]))
    if not terms:
        raise ValueError("No varying sources")

    def propagate(group):
        # Use the same four RK stages as the original ranker. At zero
        # gain a response depends only on the simulated parent levels.
        fields = np.stack(group, axis=2)
        forcing = np.einsum("ti,tij->tj", design.b, fields)
        out = np.empty_like(forcing)
        offset = 0
        for size in design.sizes:
            dy = np.zeros(forcing.shape[1])
            for j in range(offset, offset + size):
                dy = design.a[j] * dy + forcing[j]
                out[j] = dy
            offset += size
        return out[parts - 1 :: parts] * w[keep, None]

    simple, flexible = directions(terms)
    site = panel.site(propagate(simple), propagate(flexible))
    return choice.decide(panel.base(), {y: site})
