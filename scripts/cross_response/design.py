"""Generate and rank nested graph edits without benchmark or target names.

A direction is ranked by how much of a residual lies in its span after
projecting out the pre-existing isolated gains. Only the nominated directions
receive guarded fits. All projections are computed on the fitting subset.
"""

from __future__ import annotations

import numpy as np

from . import measure, projection, structure

SLOTS = 4
ARMS = ("coefficients", "levels", "response")
RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)


def menu(parent: dict, rows: list[dict], pair: dict):
    """Zero gain recovers the original equations, including their initial values."""
    step, lag = structure.duration(rows, pair)
    horizon = max(float(r["time"][-1] - r["time"][0]) for r in rows)
    times = sorted({min(horizon, max(step, x * lag)) for x in RATIOS})
    for driver in sorted(parent["contract"]["external_inputs"]):
        yield driver, "direct", None
        for tau in times:
            for form in ("filtered", "both"):
                yield driver, form, tau


def _distance(block: np.ndarray, size: np.ndarray | None = None) -> tuple[float, int]:
    """Squared distance to a column space. Equilibrate columns before SVD."""
    b = block[:, 0]
    a = block[:, 1:]
    norm = np.linalg.norm(a, axis=0)
    # Nearly equal columns from two independently integrated events must
    # not become unit-length "opportunities" after equilibration.
    keep = norm > 0.0 if size is None else norm > np.sqrt(np.finfo(float).eps) * size
    if not keep.any():
        return float(b @ b), 0
    u, values, _ = np.linalg.svd(a[:, keep] / norm[keep], full_matrices=False)
    selected = u[:, values > values[0] * max(a.shape) * np.finfo(float).eps]
    residual = b - selected @ (selected.T @ b)
    return float(residual @ residual), selected.shape[1]


def screen(model, rows, curves, ref, pair):
    """Potential gain from a subspace. No new parameter estimates are retained."""
    target = pair["target"]
    keys = structure.linear(model, rows, target)
    blocks = projection.basis(model, rows, target, keys)
    scale = ref["scales"][target]
    parts = []
    for name, block in blocks.items():
        if not np.allclose(
            block[:, 0],
            curves[name]["predicted"][target],
            rtol=2e-10,
            atol=scale * 2e-10,
        ):
            raise ValueError("Graph expansion failed to nest the reference")
        b = block[1:].copy()
        b[:, 0] -= curves[name]["observed"][target][1:]
        parts.append(b / (scale * np.sqrt(len(b) * len(blocks))))
    delta = (blocks[pair["on"]] - blocks[pair["off"]])[pair["start"] :]
    _, truth, _ = measure.changes(pair, curves)
    delta[:, 0] -= truth
    levels, level_rank = _distance(np.concatenate(parts))
    unit = pair["rms"] * np.sqrt(len(delta))
    size = sum(
        np.linalg.norm(blocks[pair[side]][pair["start"] :, 1:], axis=0)
        for side in ("on", "off")
    )
    response, contrast_rank = _distance(delta / unit, size / unit)
    return {
        "levels": levels,
        "response": response,
        "complexity": list(structure.complexity(model)),
        "level_rank": level_rank,
        "contrast_rank": contrast_rank,
        "directions": len(keys),
        "rollouts": len(keys) + 1,
    }


def nominations(
    parent: dict, rows: list[dict], ref: dict, curves: dict, pair: dict
) -> dict:
    """Only the ranking criterion differs between the two structural arms."""
    base = screen(parent, rows, curves, ref, pair)
    candidates = []
    for driver, form, tau in menu(parent, rows, pair):
        entry = {"driver": driver, "form": form, "tau": tau}
        try:
            model = structure.expand(parent, rows, pair, driver, form, tau)
            score = screen(model, rows, curves, ref, pair)
            entry.update(score, status="ranked", model=model["artifact_sha256"])
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            entry.update(status="unavailable", reason=str(exc)[:140])
        candidates.append(entry)
    available = [i for i, item in enumerate(candidates) if item["status"] == "ranked"]
    order = {"coefficients": [None] * SLOTS}
    for arm in ("levels", "response"):

        def rank(i, metric=arm):
            item = candidates[i]
            return round(item[metric], 12), item["complexity"], i

        order[arm] = sorted(available, key=rank)[:SLOTS]
    return {
        "base": base,
        "menu": candidates,
        "order": order,
        "completed_screen_rollouts": base["rollouts"]
        + sum(x.get("rollouts", 0) for x in candidates),
    }


def start(parent, rows, pair, design, arm, slot):
    choice = design["order"][arm][slot]
    if choice is None:
        return parent
    item = design["menu"][choice]
    model = structure.expand(
        parent, rows, pair, item["driver"], item["form"], item["tau"]
    )
    if model["artifact_sha256"] != item["model"]:
        raise ValueError("Nominated extension changed")
    return model
