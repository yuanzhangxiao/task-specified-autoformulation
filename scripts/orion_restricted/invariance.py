"""Parameters absent from the entire unforced field and initialization map."""

from __future__ import annotations

import casadi as ca
import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.orion_feedback.data import Event
from scripts.orion_reentry import clock


def dependencies(rhs, start, params) -> list[int]:
    """Test symbolic presence after restricting to zero stored and present drive."""
    if not start[0].is_zero() or not rhs[0].is_zero():
        raise ValueError("No invariant zero filter")
    graph = ca.vertcat(start, *rhs)
    active = ca.which_depends(graph, params, 1, False)
    return [i for i, used in enumerate(active) if used]


def design(family: str, scales: dict) -> dict:
    """Construct the free-coordinate mask without evaluating at fitted coefficients."""
    if (
        scales["input_origin"] != 0
        or not np.isfinite(scales["input"])
        or scales["input"] <= 0
    ):
        raise ValueError("Zero command must remain exactly zero after centering")
    box = clock.bounds(family)
    bounds = list(box.values())
    if bounds[9][0] <= 0:
        raise ValueError("Singular input normalization")
    p = ca.SX.sym("p", len(box))
    x = ca.SX.sym("x", 3)
    observed = ca.SX.sym("observed")
    initial = ca.vertcat(0, p[10], p[11], observed)
    rhs = clock.field(
        [ca.SX(0), *ca.vertsplit(x)], ca.SX(0), ca.vertsplit(p), family, ca
    )
    frozen = dependencies(rhs, initial, p)
    free = [i for i in range(len(box)) if i not in frozen]
    if not free or free[-1] != len(box) - 1 or len(free) < 2:
        raise ValueError("No nested transient subspace")
    names = list(box)
    return {
        "frozen": frozen,
        "free": free,
        "names": names,
        "symbolic_filter_zero": True,
        "free_names": [names[i] for i in free],
        "fixed_names": [names[i] for i in frozen],
    }


def check_mask(mask, base, point, arm):
    """Release only absent coordinates. Keep the original unchanged as a control."""
    fixed = np.ones(len(base), dtype=bool)
    if arm == "edit":
        fixed[mask["free"]] = False
    elif arm == "refit":
        fixed[mask["free"][:-1]] = False
    elif arm != "original":
        raise ValueError("Unknown graph")
    if not np.array_equal(np.asarray(base)[fixed], np.asarray(point)[fixed]):
        raise ValueError("Changed protected coordinate")
    return int(np.sum(~fixed))


def replay(data: list[Event], family: str, point) -> dict:
    """Hash exact numeric histories at all distinct fitting grids and starts."""
    box = np.array(list(clock.bounds(family).values()))
    p = np.asarray(point)
    if p.shape != (len(box),) or not np.all((box[:, 0] <= p) & (p <= box[:, 1])):
        raise ValueError("Inadmissible coordinates")
    histories = {}
    for e in data:
        y0 = float(e.y[0])
        key = content_hash([e.t.tolist(), y0])
        if key in histories:
            continue
        probe = Event(e.t, np.zeros_like(e.u), np.asarray([y0]))
        z = clock.replay(probe, p, family, 8)
        if np.any(z[:, 0] != 0.0) or z[0, -1] != y0:
            raise ValueError("Unforced filter or measured start differs")
        histories[key] = content_hash(z.tolist())
    if not histories:
        raise ValueError("Empty control panel")
    return {"histories": histories, "factor": 8, "states": 4}
