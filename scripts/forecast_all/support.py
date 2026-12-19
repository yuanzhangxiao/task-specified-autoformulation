"""Report changes of joint design at the level of numerical precision.

No target histories, likelihoods, or fitted coefficients are inspected here.
The warning cannot alter either a prediction or a hypothesis assessment.
"""

from __future__ import annotations

import numpy as np

ROLES = ("inputs", "auxiliaries", "initial", "covariates")


def _matrix(role: str, names: list[str], events: list[dict]) -> np.ndarray:
    return np.column_stack(
        [np.concatenate([np.atleast_1d(e[role][k]) for e in events]) for k in names]
    ).astype(float)


def _residual(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x - (x @ basis.T) @ basis, axis=1)


def monitor(events: list[dict]) -> dict:
    """Record the affine span of varying quantities within each channel role."""
    if not events or any(e.keys() != {"time", *ROLES} for e in events):
        raise ValueError("Use only event designs")
    out = {}
    for role in ROLES:
        keys = sorted(events[0][role])
        if not keys:
            continue
        raw = _matrix(role, keys, events)
        width = np.ptp(raw, axis=0)
        keep = width > 0
        if keep.sum() < 2:
            continue
        data = raw[:, keep]
        start = data[0]
        scale = width[keep]
        x = (data - start) / scale
        _, s, v = np.linalg.svd(x, full_matrices=False)
        # A numerical rank convention, independent of scientific tolerances.
        tol = np.finfo(float).eps * max(x.shape)
        basis = v[s > tol * s[0]]
        if len(basis) == x.shape[1]:
            continue
        names = [k for k, b in zip(keys, keep, strict=True) if b]
        out[role] = {
            "names": names,
            "origin": start,
            "scale": scale,
            "basis": basis,
            "tolerance": tol,
            "largest": float(max(_residual(x, basis))),
        }
    return out


def changed(summary: dict, event: dict) -> dict:
    """Detect a formerly inseparable combination, including after unit conversion."""
    if event.keys() != {"time", *ROLES}:
        raise ValueError("Outcome histories are forbidden")
    flags = {}
    for role, q in summary.items():
        x = (_matrix(role, q["names"], [event]) - q["origin"]) / q["scale"]
        distance = _residual(x, q["basis"])
        bound = q["largest"] + q["tolerance"] * (1 + np.linalg.norm(x, axis=1))
        indices = np.flatnonzero(distance > bound)
        if indices.size:
            flags[role] = {
                "names": q["names"],
                "first_index": int(indices[0]),
                "count": int(indices.size),
                "training_rank": len(q["basis"]),
                "maximum_distance": float(max(distance)),
            }
    return flags
