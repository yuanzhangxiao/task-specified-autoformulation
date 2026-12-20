"""Transport free trajectories under changes in time, input and output units."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.orion_nested.scratch import FAMILIES


def verify(model: dict, family: str):
    """Check an intact, same-family stable model before using any coefficient."""
    m = FAMILIES[family]
    if (
        model.get("artifact_sha256")
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
        or model["protocol"] != m.VERSION
        or model["equations"] != m.equations()
        or model["route"] != "stable"
        or set(model["parameters"]) != set(m.NAMES)
        or len(model["orientation"]) != 2
        or any(x not in (-1, 1) for x in model["orientation"])
    ):
        raise ValueError("Incompatible fit or changed equation")
    scales = model["scales"]
    point = np.array([model["parameters"][k] for k in m.NAMES])
    if (
        not all(math.isfinite(x) for x in scales.values())
        or min(scales[k] for k in ("time", "input", "output")) <= 0
        or not ((point >= m.LOW) & (point <= m.HIGH)).all()
    ):
        raise ValueError("Invalid units or coefficient bounds")


def transform(
    family: str, params: dict, old: dict, signs: list, new: dict, target_signs: list
) -> dict:
    """Exact continuous conjugacy before projection, with a common input origin.

    Time, command and output obey ds_old/ds_new=r, u_new=c*u_old and
    y_new=d*y_old+e. The activation follows the sign of d. The cubic
    recovery variable has inverse time units. The bounded follower does not.
    """
    if old["input_origin"] != new["input_origin"]:
        raise ValueError("Changed input origin is outside the exact map")
    r = new["time"] / old["time"]
    c = target_signs[0] * signs[0] * old["input"] / new["input"]
    d = target_signs[1] * signs[1] * old["output"] / new["output"]
    e = target_signs[1] * (old["output_origin"] - new["output_origin"]) / new["output"]
    s = math.copysign(1, d)
    scale = {
        "memory_rate": r,
        "output_rate": r,
        "input_shape": 1 / abs(c),
        "tilt": s,
        "activation0": s,
        "threshold_shift": s,
        "tilt_gain": s / c,
        "memory_read": s / c,
        "activation_scale": 1.0,
        "amplitude": r * abs(d),
    }
    if family == "v3":
        scale.update(
            self_gain=r,
            frequency=r,
            recovery_rate=r,
            recovery0=r * s,
            frequency_gain=1 / c,
            self_modulation=1 / c,
            recovery_read=1 / r,
            fast_gain=r * s / c,
            opponent_gain=r * r * s / c,
            memory_innovation=r * r * s / c**2,
            activation_innovation=r * r / c,
        )
    elif family == "v4":
        scale.update(
            activation_rate=r,
            follower_rate=r,
            follower0=s,
            follower_read=1.0,
            fast_gain=s / c,
            fast_modulation=s / c**2,
            follower_gain=r * s / c,
            follower_modulation=r * s / c**2,
            excess_gain=1.0,
            restoring=1.0,
            speed_gain=1.0,
        )
    else:
        raise ValueError("Unsupported dynamics")
    if set(params) != set(scale) | {"bias"}:
        raise ValueError("Unrecognized coefficients")
    mapped = {k: params[k] * factor for k, factor in scale.items()}
    mapped["bias"] = r * (d * params["bias"] + params["output_rate"] * e)
    if not all(math.isfinite(x) for x in mapped.values()):
        raise ValueError("Nonfinite transport")
    return mapped


def seed(
    family: str, model: dict, scales: dict, signs: list, decay: float | None
) -> dict:
    """Constrain a starting vector only after recording its exact transformation."""
    verify(model, family)
    m = FAMILIES[family]
    params = transform(
        family,
        model["parameters"],
        model["scales"],
        model["orientation"],
        scales,
        signs,
    )
    p = np.array([params[k] for k in m.NAMES])
    start = np.clip(p, m.LOW, m.HIGH)
    clipped = [k for i, k in enumerate(m.NAMES) if start[i] != p[i]]
    if decay is not None:
        if not m.LOW[1] <= decay <= m.HIGH[1]:
            raise ValueError("Invalid outer decay")
        start[1] = decay
    return {
        "raw": p.tolist(),
        "start": start.tolist(),
        "projected": clipped,
        "pinned_decay": decay,
        "decay_shift": float(start[1] - p[1]),
    }
