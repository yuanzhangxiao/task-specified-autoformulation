"""Training-only evidence for refitting or probing a terminal affine readout."""

from __future__ import annotations

from numbers import Real

import numpy as np

from autoformalism.research.cascade_disposal import solve
from autoformalism.research.feasible_readout import Readout, _solve
from autoformalism.research.revision_search import MARGIN_SD
from autoformalism.research.staged_fit_search import Search


def _event_design(
    lengths: list[int], design: np.ndarray, response: np.ndarray, sd: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exclude t0, preserving each event's mean square even on unequal grids."""
    width = max(lengths) - 1
    a = np.zeros((len(lengths), width, design.shape[1]))
    y = np.zeros((len(lengths), width))
    start = 0
    for j, size in enumerate(lengths):
        n = size - 1
        use = slice(start + 1, start + size)
        # The solver takes one equally sized block per cap. Zero padding
        # after this rescaling leaves both the objective and each cap intact.
        weight = np.sqrt(width / n) / sd
        a[j, :n] = design[use] * weight
        y[j, :n] = response[use] * weight
        start += size
    return a.reshape(-1, design.shape[1]), y.ravel()


def _constraints(
    e: Search, target: str, rd: Readout, base: np.ndarray, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Impose magnitude signs and sampled physical floors including t0."""
    domain = e.contract["target_domains"][target]
    if domain not in {"nonnegative", "positive", "unspecified"}:
        raise ValueError("Unknown target domain")
    offset = e.spec.get("evidence", {}).get("offsets", {}).get(target)
    floor = np.full(len(base), -np.inf if domain == "unspecified" else 0.0)
    if offset is not None:
        if not all(offset in row.auxiliaries for row in e.rows):
            raise ValueError("Expected a public auxiliary offset")
        observed = np.concatenate([row.auxiliaries[offset] for row in e.rows])
        floor[: len(rd.obs)] = np.maximum(floor[: len(rd.obs)], observed)
    use = floor != -np.inf
    c = np.vstack([design[use], np.eye(len(rd.keys))[rd.positive]])
    d = np.r_[
        floor[use] + MARGIN_SD * e.scales[target] - base[use],
        np.zeros(len(rd.positive)),
    ]
    if not len(c):  # The common solver requires at least one row.
        return np.zeros((1, len(rd.keys))), np.array([-1.0])
    return c, d


def _relaxation(a: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Cross-check SVD least squares with the orthogonal projection residual."""
    z, _, rank, s = np.linalg.lstsq(a, y, rcond=None)
    if rank != a.shape[1] or s[0] >= 1e9 * s[-1]:
        raise ArithmeticError("Unresolved readout rank")
    q, _ = np.linalg.qr(a, mode="reduced")
    residual = a @ z - y
    projection = q @ (q.T @ y) - y
    if not np.allclose(residual, projection, atol=1e-9, rtol=1e-8):
        raise ArithmeticError("Unverified least-squares projection")
    # Squared distance from this residual to the least-squares residual is
    # at most ||A.T r||^2 / sigma_min^2. Discount that numerical uncertainty.
    excess = np.linalg.norm(a.T @ residual) ** 2 / s[-1] ** 2
    lower = (residual @ residual - excess) / len(y)
    if not np.isfinite(lower):
        raise ArithmeticError("Nonfinite least-squares bound")
    return z, max(0.0, float(lower))


def diagnose(
    engine: Search,
    target: str,
    params: dict,
    extra: list,
    caps: np.ndarray,
    *,
    reference: float,
) -> dict:
    """Test exclusive readout gains with every upstream trajectory frozen.

    The unrestricted relaxation drops signs, floors and event caps. Only a
    numerically resolved miss there warrants a structure probe. A guarded
    solution is a proposed refit subject to the caller's independent replay.
    """
    e = engine
    if (
        set(params) != set(e.keys)
        or any(
            not isinstance(v, Real) or isinstance(v, bool)
            for v in (*params.values(), reference)
        )
        or not np.isfinite(reference)
        or reference < 0
    ):
        raise ValueError("Expected complete parameters and a finite NMSE reference")
    x = e.vector(params)
    caps = np.asarray(caps)
    if not np.isfinite(x).all() or not np.array_equal(x[~e.free], e.start[~e.free]):
        raise ValueError("Invalid or changed fixed parameters")
    if (
        caps.shape != (len(e.rows),)
        or caps.dtype.kind not in "fiu"
        or not np.isfinite(caps).all()
        or min(caps) < 0
    ):
        raise ValueError("Expected one nonnegative NMSE budget per training event")
    if any(not r.trajectory_id.startswith("train_") for r in [*e.rows, *extra]):
        raise ValueError("Only training schedules may be diagnosed")
    result = {
        "target": target,
        "scope": "exclusive readout coefficients at fixed upstream trajectories",
        "reference": float(reference),
        "action": "unresolved",
        "current_nmse": None,
        "unrestricted_nmse": None,
        "floor_nmse": None,
        "guarded_nmse": None,
        "guarded_parameters": None,
        "events": [
            {"trajectory_id": row.trajectory_id, "cap": float(cap)}
            for row, cap in zip(e.rows, caps, strict=True)
        ],
    }
    records = e.records + [e.model.record(r) for r in extra]
    try:
        rd = Readout(e, target, records)
    except ValueError as exc:
        return result | {"action": "unsupported", "reason": str(exc)}
    result["readout"] = rd.keys
    sd = e.scales[target]
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Expected a positive training scale")

    def save(label: str, z: np.ndarray) -> float:
        losses = np.mean((a @ z - y).reshape(len(caps), -1) ** 2, axis=1)
        if not np.isfinite(losses).all():
            raise ArithmeticError("Nonfinite event losses")
        if label == "guarded" and np.max(losses - caps) > 2e-8:
            raise ArithmeticError("Guarded solution violated event budgets")
        key = label + "_nmse"
        for row, loss in zip(result["events"], losses, strict=True):
            row[key] = float(loss)
        result[key] = float(losses.mean())
        return result[key]

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            values = e.model.run(records, x)
            base, design = rd._design(values)
            n = len(rd.obs)
            a, y = _event_design(rd.lengths[: len(caps)], design, rd.obs - base[:n], sd)
            c, d = _constraints(e, target, rd, base, design)
            current = x[rd.indices]
            current[rd.positive] = np.abs(current[rd.positive])
            actual = np.concatenate([v[rd.target] for v, _ in values])
            if not np.allclose(actual, base + design @ current, atol=1e-9, rtol=1e-9):
                raise ArithmeticError("Readout design does not reproduce the rollout")
            original = save("current", current)
            free, lower = _relaxation(a, y)
            unrestricted = save("unrestricted", free)
            if unrestricted > original + 1e-9:
                raise ArithmeticError("Unrestricted fit failed to recover current loss")
            lower = min(lower, unrestricted)
            result["numerical_lower_bound"] = lower
            if lower > reference + 1e-9:
                result.update(
                    action="probe_structure",
                    reason="Free gains miss the reference on frozen trajectories",
                )
            floor = _solve(a, y, c, d)
            save("floor", floor)
            guarded, _ = solve(a, y, c, d, caps)
            guarded[rd.positive] = np.maximum(guarded[rd.positive], 0)
            if np.min(c @ guarded - d) < -1e-8:
                raise ArithmeticError("Guarded solution violated physical constraints")
            candidate = x.copy()
            candidate[rd.indices] = guarded
            replay = np.concatenate(
                [v[rd.target] for v, _ in e.model.run(records, candidate)]
            )
            if not np.allclose(replay, base + design @ guarded, atol=1e-9, rtol=1e-9):
                raise ArithmeticError("Guarded design disagrees with compiled readout")
            loss = save("guarded", guarded)
            result["guarded_parameters"] = dict(
                zip(e.keys, candidate.tolist(), strict=True)
            )
            if loss <= reference + 1e-9:
                result.update(
                    action="refit", reason="Guarded readout reaches the reference"
                )
            elif result["action"] != "probe_structure":
                result.update(
                    action="review_constraints",
                    reason="Guarded miss without a resolved unrestricted miss",
                )
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        result["unresolved"] = str(exc)
        result.setdefault("reason", str(exc))
    return result
