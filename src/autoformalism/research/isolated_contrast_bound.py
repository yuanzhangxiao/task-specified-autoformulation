"""Sample-wise accuracy limits when a correction can change one contrast member."""

from collections.abc import Collection, Mapping, Sequence

import numpy as np

from autoformalism.research.affine_direction_certificate import _outward
from autoformalism.research.contrast_nmse_screen import FIT_MARGIN_SLACK, _number


def single_active_bounds(
    bounds: Sequence[dict],
    active_events: Collection[str],
    observed: Mapping,
    baseline: Mapping,
    *,
    tolerance: float = 1e-8,
) -> list[dict]:
    """Solve each signed contrast inequality for its sole movable forecast value.

    Supply the fitting trajectories on the contrast's verified common time grid.
    Active events must include every trajectory that the candidate could change
    by the sampled time, including delayed responses after its forcing ends.
    Every other forecast is fixed to the supplied baseline. The absolute
    tolerance (weighted output units) can cover numerical uncertainty in these
    fixed values. The fitting check's relative margin slack is also allowed.
    Bounds concern the tabulated values under those assumptions.
    """
    tol = _number(tolerance)
    active = set(active_events)
    if (
        tol < 0
        or not observed
        or observed.keys() != baseline.keys()
        or not active <= observed.keys()
        or any(not isinstance(k, str) or not k.startswith("train_") for k in observed)
    ):
        raise ValueError("Expected consistent fitting events and nonnegative tolerance")
    result = []
    for b in bounds:
        i, s = b["index"], b["sign"]
        margin = _number(b["minimum_change"])
        weights = {k: _number(w) for k, w in b["weights"].items()}
        if (
            type(i) is not int
            or i < 0
            or type(s) is not int
            or s not in (-1, 1)
            or margin <= 0
            or not any(weights.values())
            or not weights.keys() <= observed.keys()
        ):
            raise ValueError("Invalid signed fitting contrast")
        fixed, measured = {}, {}
        for k in weights:
            pred, obs = np.asarray(baseline[k]), np.asarray(observed[k])
            if pred.ndim != 1 or pred.shape != obs.shape or i >= len(pred):
                raise ValueError("Contrast sample absent or forecast shape differs")
            fixed[k], measured[k] = _number(pred[i]), _number(obs[i])
        movable = sorted(k for k, w in weights.items() if w and k in active)
        row = {"index": i, "sign": s, "active_members": movable}
        if len(movable) != 1:
            result.append(row | {"status": "requires_one_active_member"})
            continue
        key = movable[0]
        weight = s * weights[key]
        offset = sum(s * w * fixed[k] for k, w in weights.items() if k != key)
        slack = tol + margin * _number(FIT_MARGIN_SLACK)
        threshold = (margin - slack - offset) / weight
        gap = threshold - measured[key] if weight > 0 else measured[key] - threshold
        result.append(
            row
            | {
                "status": "single_active_bound",
                "event": key,
                "direction": "at_least" if weight > 0 else "at_most",
                "threshold": _outward(threshold, upper=weight < 0),
                "observed": float(measured[key]),
                "baseline": float(fixed[key]),
                "contrast_slack": _outward(slack, upper=True),
                "error_lower_bound": _outward(max(0, gap), upper=False),
            }
        )
    return result
