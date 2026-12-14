"""Training-only diagnostic for opposite observed slopes at nearby T2 states."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

# Minutes and pmol/L/min. Sensitivity checks, not measurement-error bounds.
PRIMARY = (12, 0.02)
SETTINGS = (PRIMARY, (7, 0.02), (12, 0.10))
NEAR_SD, SEPARATED_SD = 0.05, 0.10
COLUMNS = ("I", "Gp", "Gt", "memory", "free_I", "free_Gp", "free_memory")
VIEWS = {
    "measured": ("I", "Gp", "Gt"),
    "reconstructed": ("I", "Gp", "Gt", "memory"),
    "replayed": ("free_I", "free_Gp", "Gt", "free_memory"),
}


def reconstruct(expression: str, params: dict, insulin: np.ndarray, initial: float):
    """Integrate a fitted affine memory with measured, linearly interpolated I.

    This retrospective diagnostic never supplies any measurements to a forecast.
    The input clock is one minute. Reject nonlinear or unsupported memory laws.
    """
    import casadi as ca

    from autoformalism.expressions.parser import RestrictedParser
    from autoformalism.fitting.casadi_initializer import _translate

    law = RestrictedParser().parse(expression, location="autoM0")
    if law.symbols - params.keys() != {"I", "autoM0"}:
        raise ValueError("Unsupported memory drivers")
    x = ca.SX.sym("x", 2)
    rhs = _translate(ca, law, params | {"I": x[0], "autoM0": x[1]})
    if not ca.is_linear(rhs, x):
        raise ValueError("Expected an affine memory")
    drive, decay = map(float, ca.vertsplit(ca.gradient(rhs, x)))
    intercept = float(ca.substitute(rhs, x, ca.SX.zeros(2)))
    if not decay < -1e-10 or not np.isfinite([drive, decay, intercept]).all():
        raise ValueError("Expected a stable finite memory")
    # Variation of constants for a linear ramp over the next minute.
    constant = np.expm1(decay) / decay
    ramp = (constant - 1) / decay
    result = np.empty_like(insulin, dtype=float)
    result[0] = initial
    for i, change in enumerate(np.diff(insulin)):
        result[i + 1] = (
            np.exp(decay) * result[i]
            + constant * (intercept + drive * insulin[i])
            + ramp * drive * change
        )
    return result


def reversals(y: np.ndarray) -> tuple[int, int, int]:
    """Locate the largest interior drawdown before the main peak."""
    second = int(y.argmax())
    if second < 3 or second == len(y) - 1:
        raise ValueError("Expected an interior main peak")
    early = y[1:second]
    trough = 1 + int(np.argmax(np.maximum.accumulate(early) - early))
    first = 1 + int(y[1 : trough + 1].argmax())
    if first == trough or y[first] <= y[first - 1]:
        raise ValueError("No distinct pre-peak decline")
    return first, trough, second


def slopes(y: np.ndarray) -> np.ndarray:
    """Compare ±1 and ±3 minute central differences and both 3-minute sides."""
    return np.stack(
        (
            (y[:, 4:-2] - y[:, 2:-4]) / 2,
            (y[:, 6:] - y[:, :-6]) / 6,
            (y[:, 6:] - y[:, 3:-3]) / 3,
            (y[:, 3:-3] - y[:, :-6]) / 3,
        )
    )


def _pair(distance: np.ndarray, mask: np.ndarray, rising, falling, point) -> dict:
    """Report a closest-pair witness, not a count of independent samples."""
    if not mask.any():
        return {"status": "no_comparable_pairs"}
    valid = np.where(mask, distance, np.inf)
    i, j = np.unravel_index(valid.argmin(), valid.shape)
    return {
        "status": "checked",
        "minimum_max_sd": float(valid[i, j]),
        "rise": point(*rising[i]),
        "fall": point(*falling[j]),
    }


def feedback(comparisons: list[dict], *, missed: bool) -> dict:
    """Request a test only when the contrast survives each perturbation."""
    if not comparisons or any(
        c[k]["status"] != "checked" for c in comparisons for k in VIEWS
    ):
        return {
            "action": "insufficient_slope_support",
            "text": "Opposing changes were not resolved under every check.",
        }
    spans = {}
    for view in VIEWS:
        distances = [c[view]["minimum_max_sd"] for c in comparisons]
        spans[view] = [min(distances), max(distances)]
    if (
        missed
        and spans["measured"][1] <= NEAR_SD
        and min(spans[k][0] for k in ("reconstructed", "replayed")) > SEPARATED_SD
    ):
        return {
            "action": "probe_existing_memory_interaction",
            "text": (
                "Predicted insulin rises during the observed dip. Levels nearly "
                "coincide during the dip and renewed rise, but their insulin "
                "histories differ. Test a joint dependence on the existing "
                "insulin memory and current signals before adding another state."
            ),
            "distances_sd": spans,
        }
    return {"action": "no_specific_request", "distances_sd": spans}


def compare(
    ids: list[str],
    signals: np.ndarray,
    *,
    separation: int,
    floor: float,
) -> dict:
    """Match one aligned event per dose on the shared post-meal horizon.

    Exclude nearby times in the same trace. Other doses remain eligible at
    any time. The insulin forcing and its filtered state must both be zero.
    """
    a = np.asarray(signals, dtype=float)
    if (
        a.ndim != 3
        or a.shape[0] != len(ids)
        or not ids
        or len(set(ids)) != len(ids)
        or not all(k.startswith("train_") for k in ids)
        or a.shape[1] < 10
        or a.shape[2] != len(COLUMNS)
        or not np.isfinite(a).all()
        or separation < 7
        or not 0 < floor < np.inf
    ):
        raise ValueError("Invalid training signal panel or overlapping windows")
    scale = np.std(a, axis=(0, 1))
    if (scale <= 1e-12).any():
        raise ValueError("Degenerate state coordinate")
    y = a[:, :, 0]
    estimates = slopes(y)
    turning = np.array([reversals(curve) for curve in y])
    rise = np.argwhere(estimates.min(axis=0) > floor) + np.array([0, 3])
    fall = np.argwhere(estimates.max(axis=0) < -floor) + np.array([0, 3])
    different = rise[:, None, 0] != fall[:, 0]
    allowed = different | (abs(rise[:, None, 1] - fall[:, 1]) >= separation)
    dip = (fall[:, 1] > turning[fall[:, 0], 0]) & (fall[:, 1] < turning[fall[:, 0], 1])
    renewed = (rise[:, 1] > turning[rise[:, 0], 1]) & (
        rise[:, 1] < turning[rise[:, 0], 2]
    )

    def point(g, t):
        local = estimates[:, g, t - 3]
        return {
            "event": ids[g],
            "minute_after_onset": int(t),
            "slope_range": [float(local.min()), float(local.max())],
            "coordinates": dict(zip(COLUMNS, a[g, t].tolist(), strict=True)),
        }

    views = {}
    for name, keys in VIEWS.items():
        cols = [COLUMNS.index(k) for k in keys]
        state = a[:, :, cols] / scale[cols]
        dist = cdist(state[tuple(rise.T)], state[tuple(fall.T)], "chebyshev")

        def nearest(mask, d=dist):
            return _pair(d, mask, rise, fall, point)

        views[name] = {
            "all": nearest(allowed),
            "cross_dose": nearest(different),
            "dip_vs_any_rise": nearest(allowed & dip),
            "dip_vs_renewed_rise": {
                key: nearest(
                    allowed & ~different & dip & (fall[:, 0] == i) & renewed[:, None]
                )
                for i, key in enumerate(ids)
            },
        }
    return {
        "units": dict(zip(COLUMNS, scale.tolist(), strict=True)),
        "min_separation": separation,
        "slope_floor": floor,
        "dip_centers": {
            key: int(np.count_nonzero(dip & (fall[:, 0] == i)))
            for i, key in enumerate(ids)
        },
        "views": views,
    }
