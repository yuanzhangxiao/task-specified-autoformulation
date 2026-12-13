"""Continue the two independent protected searches without pooling starting points."""

from __future__ import annotations

import numpy as np

from autoformalism.research.revision_search import ResponseObjective, _bounded
from autoformalism.staged_topology import content_hash

LIMITS = (2000, 2000)
FRACTIONS = (0.25, 0.0625)


def recover(obj: ResponseObjective, saved: dict, previous: dict, index: int) -> dict:
    """Reuse only this branch's retained vector or shrink its original perturbation."""
    e = obj.engine
    if (
        index not in (0, 1)
        or saved["fit_data_sha256"] != content_hash(e.train)
        or saved["fit_ids"] != [r.trajectory_id for r in e.rows]
        or saved["starts"] != [x.tolist() for x in e.starts]
        or saved["coordinates"] != e.keys
    ):
        raise ValueError("Different start or fitting subset")
    stage = previous["attempts"][index]["retained_stage"]
    shots = saved["policies"]["protected"][index]
    if stage is None:
        if index != 1 or any(s["parameters"] is not None for s in shots):
            raise ValueError("Unexpected missing incumbent")
        x = None
    else:
        x = e.vector(shots[stage]["parameters"])
    stages = []
    original = e.units
    try:
        for step, limit in enumerate(LIMITS):
            fraction = None
            if x is None:
                fraction = FRACTIONS[step]
                x = e.start + fraction * (e.starts[1] - e.start)
                if np.array_equal(x, e.start):
                    raise ValueError("Duplicate restart")
            # Scale trial steps to current magnitudes. The original scales remain
            # the authority for the terminal check and independent qualification.
            e.units = np.maximum(original, abs(x))
            shot = _bounded(obj, x, True, limit)
            shot.update(initial=x.tolist(), perturbation_fraction=fraction)
            stages.append(shot)
            if shot["terminal_matches"]:
                break
            if shot["parameters"] is not None:
                x = e.vector(shot["parameters"])
            elif fraction is not None:
                x = None
    finally:
        e.units = original
    return {"source_stage": stage, "stages": stages, "index": index}
