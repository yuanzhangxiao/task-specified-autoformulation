"""Training-only stopping evidence for a scalar relaxation with additive gains.

The experiment changes the integration ceiling only. A second feasible vector
with similar predictions witnesses ambiguity at the stated tolerances. It does
not give a confidence interval or establish structural nonidentifiability.
"""

from __future__ import annotations

from copy import copy

import numpy as np

from autoformalism.research import revision_qualification as qualification
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.adaptive_revision import near_bound
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.research.revision_search import ResponseObjective
from autoformalism.research.staged_fitting import _settled

POLICY = {
    "grid_sd": 0.001,
    "relative_loss": 0.0025,
    "absolute_loss": 1e-10,
    "event_target_rms_sd": 0.01,
    "sample_sd": 0.05,
    "contrast_fraction": 0.02,
    "event_factor": 1.10,
    "rate_factor": 2.0,
    "interior_log_spread": 0.05,
    "min_projected_rms_per_log_rate": 0.01,
    "derivative_rtol": 0.01,
}


def _loss(obj: ResponseObjective, errors: np.ndarray) -> float:
    residual = obj.residual(errors, True)
    return float(residual @ residual / obj.engine.obs.size)


def compare(obj: ResponseObjective, before: np.ndarray, after: np.ndarray) -> dict:
    """Compare aligned free predictions. Guard rare contrasts and localized errors."""
    e = obj.engine
    if before.shape != e.obs.shape or after.shape != e.obs.shape:
        raise ValueError("Unaligned predictions")
    a, b = ((y - e.obs) / e.scale[:, None] for y in (before, after))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ArithmeticError("Nonfinite comparison")
    delta = b - a
    initial, final = _loss(obj, a), _loss(obj, b)
    worst = 0.0
    regressions = []
    cursor = 0
    for row in e.rows:
        end = cursor + len(row.time)
        block = slice(cursor + 1, end)
        worst = max(worst, float(np.sqrt(np.mean(delta[:, block] ** 2, axis=1)).max()))
        if np.mean(b[:, block] ** 2) > (
            POLICY["event_factor"] * np.mean(a[:, block] ** 2) + 1e-12
        ):
            regressions.append(row.trajectory_id)
        cursor = end
    contrasts = []
    target = e.obs[obj.channel] / e.scale[obj.channel]
    for on, off, peak, *_ in obj.pairs:
        signal = target[on] - target[off]
        shift = delta[obj.channel, on] - delta[obj.channel, off]
        contrasts.extend(
            [
                np.linalg.norm(shift) / np.linalg.norm(signal),
                abs(shift[peak] / signal[peak]),
            ]
        )
    contrast = float(max(contrasts))
    maximum = float(np.max(abs(delta)))
    small = (
        abs(initial - final)
        <= initial * POLICY["relative_loss"] + POLICY["absolute_loss"]
        and worst <= POLICY["event_target_rms_sd"]
        and maximum <= POLICY["sample_sd"]
        and contrast <= POLICY["contrast_fraction"]
        and not regressions
    )
    return {
        "stable": small,
        "before": initial,
        "after": final,
        "relative_gain": (initial - final) / initial if initial else None,
        "event_target_rms_sd": worst,
        "max_sd": maximum,
        "contrast_fraction": contrast,
        "event_regressions": regressions,
    }


def _qualified_probe(obj: ResponseObjective, item: dict, point: np.ndarray) -> dict:
    """Replay fixed coefficients, including the input toggle and meal removals."""
    params = dict(zip(obj.engine.keys, point.tolist(), strict=True))
    shot = {"parameters": params, "calls": 0, "stop": "diagnostic"}
    audit = qualification._arm(obj, item, "protected", [[shot]], None)
    gap = audit.get("audit", {}).get("features", {}).get("grid_gap")
    return {
        "passed": audit["passed"] and gap is not None and gap <= POLICY["grid_sd"],
        "grid_gap": gap,
        "reasons": audit["reasons"],
        "loss": audit.get("loss"),
    }


def _paired(shots: list[dict]) -> bool:
    return all(s["passed"] for s in shots) and _settled(
        {"attempts": [s["attempt"] for s in shots]}
    )


def _interior_screen(obj, x, base, predict, index) -> dict:
    """Does a log-rate perturbation survive the best local nuisance adjustment?

    Use only factual observations. Evaluate the original graph in the free
    coordinates, including every fitted readout, at two difference scales.
    """
    e = obj.engine
    units = np.maximum(abs(x), e.units)
    units[index] = 1.0  # the coordinate already encodes log(k * scale)
    previous = {}
    norms = []
    try:
        for step in (1e-5, 5e-6):
            columns = {}
            for j in np.flatnonzero(e.free):
                d = np.zeros_like(x)
                d[j] = step * units[j]
                if x[j] - d[j] < obj.low[j] or x[j] + d[j] > obj.high[j]:
                    return {"status": "bound"}
                right = (predict(x + d) - base) / (step * e.scale[:, None])
                left = (base - predict(x - d)) / (step * e.scale[:, None])
                column = ((right + left) / 2).ravel()
                tolerance = POLICY["derivative_rtol"] * max(
                    np.linalg.norm(column), 1e-10
                )
                if np.linalg.norm(right - left) > tolerance or (
                    previous and np.linalg.norm(column - previous[j]) > tolerance
                ):
                    return {"status": "unstable_derivative"}
                columns[j] = column
            previous = columns
            target = columns[index]
            others = np.column_stack([c for j, c in columns.items() if j != index])
            adjustment, _, rank, _ = np.linalg.lstsq(others, target, rcond=1e-8)
            if rank < others.shape[1]:
                return {"status": "uncertain_nuisance_rank"}
            norms.append(float(np.sqrt(np.mean((target - others @ adjustment) ** 2))))
    except (ArithmeticError, np.linalg.LinAlgError):
        return {"status": "invalid_local_probe"}
    resolved = min(norms) >= POLICY["min_projected_rms_per_log_rate"] and np.isclose(
        *norms, rtol=POLICY["derivative_rtol"], atol=1e-10
    )
    return {
        "status": "locally_separated" if resolved else "uncertain",
        "projected_rms_per_log_rate": norms,
    }


def advance(
    obj: ResponseObjective, item: dict, previous: list[dict], current: list[dict]
) -> dict:
    """Take one decision after two independent stages, before any finer fit.

    The current grid is m. Compare parameters on 2m with no reprojection.
    Admit doubled-rate witnesses only after a full 2m/4m qualification.
    """
    e = obj.engine
    m = e.substeps
    if (
        len(previous) != 2
        or len(current) != 2
        or m not in (4, 8, 16, 32)
        or any(s["grid"] != [m, 2 * m] for s in current)
        or any(s.get("grid", [2, 4]) != [m // 2, m] for s in previous)
    ):
        raise ValueError("Expected paired successive stages")
    rate = identify(obj)
    info = {
        "steps": m,
        "comparisons": [],
        "probes": [],
        "replays": 0,
        "finer_replays": 0,
    }

    def decision(action, reason, support="undetermined"):
        if action == "refine" and m == 32:
            action = "resolution_limit"
        return info | {"action": action, "reason": reason, "rate_support": support}

    if not _paired(current):
        # A failed qualification may have no safe vector to propagate.
        return decision("recover", "failed_qualification_or_unsettled_fit")
    vectors = [e.vector(s["parameters"]) for s in current]
    rates = [rate.value(x) for x in vectors]
    info["rates"] = rates
    for s, old, k in zip(current, previous, rates, strict=True):
        if (
            not np.isclose(s["bound"], rate.maximum, atol=0, rtol=1e-10)
            or not np.isclose(2 * old["bound"], rate.maximum, atol=0, rtol=1e-10)
            or not np.isclose(k, s["rate"], atol=0, rtol=1e-10)
            or k > rate.maximum * (1 + 1e-10)
            or s["at_bound"] != near_bound(k, rate.maximum)
        ):
            raise ValueError("Inconsistent rate or ceiling")
    if any(
        s["grid_gap"] is None or not 0 <= s["grid_gap"] <= POLICY["grid_sd"]
        for s in current
    ):
        return decision("refine", "grid_disagreement")
    capped = [s["at_bound"] for s in current]
    if any(capped) and not all(capped):
        return decision("refine", "mixed_boundary")
    if all(capped):
        if m == 4 or not _paired(previous) or not all(s["at_bound"] for s in previous):
            return decision("refine", "need_two_qualified_boundary_stages")
        for old, new in zip(previous, current, strict=True):
            if abs(old["loss"] - new["loss"]) > (
                old["loss"] * POLICY["relative_loss"] + POLICY["absolute_loss"]
            ):
                return decision("refine", "loss_still_changing")

    fine = copy(obj)
    fine.engine = copy(e)
    fine.engine.set_resolution(2 * m)

    def predict(point, grid=None):
        info["finer_replays" if grid else "replays"] += 1
        model, records = grid or (fine.engine.model, fine.engine.records)
        values = model.run(records, point)
        if not fine.engine._admissible(values):
            raise ArithmeticError("Sampled state or output domain")
        return np.concatenate([y for y, _ in values], axis=1)

    try:
        curves = [predict(x) for x in vectors]
        info["starts"] = compare(obj, curves[0], curves[1])
        if (
            not info["starts"]["stable"]
            or not compare(obj, curves[1], curves[0])["stable"]
        ):
            return decision("recover", "different_start_predictions")
        if not any(capped):
            if abs(np.log(rates[0] / rates[1])) > POLICY["interior_log_spread"]:
                return decision("interior", "different_interior_rates")
            info["screens"] = [
                _interior_screen(fine, x, y, predict, rate.index)
                for x, y in zip(vectors, curves, strict=True)
            ]
            if all(r["status"] == "locally_separated" for r in info["screens"]):
                return decision("interior", "two_interior_fits", "locally_separated")
            return decision("interior", "inconclusive_sensitivity")
        for old, curve in zip(previous, curves, strict=True):
            change = compare(obj, predict(e.vector(old["parameters"])), curve)
            info["comparisons"].append(change)
            if not change["stable"]:
                return decision("refine", "predictions_still_changing")
        model = solver._Rollout(e.graph, e.formula, e.names, 4 * m)
        grid = (model, [model.record(r) for r in e.rows])
        for k, x, curve in zip(rates, vectors, curves, strict=True):
            shifted = rate.change(x, POLICY["rate_factor"] * k)
            change = compare(obj, curve, predict(shifted))
            info["probes"].append(change)
            if not change["stable"]:
                return decision("refine", "material_rate_response")
            check = _qualified_probe(fine, item, shifted)
            change["qualification"] = check
            if not check["passed"]:
                return decision("refine", "unverified_rate_probe")
            # A small grid gap in SD can still mask a material change in a
            # near-zero loss. Repeat the entire comparison at the audit resolution.
            finer = compare(obj, predict(x, grid), predict(shifted, grid))
            change["finer"] = finer
            if not finer["stable"] or not np.isclose(
                finer["after"], check["loss"], rtol=1e-9, atol=1e-12
            ):
                return decision("refine", "finer_rate_response")
    except ArithmeticError:
        return decision("refine", "invalid_replay")
    return decision(
        "retain", "stable_under_rate_gain_doubling", "weak_along_gain_ratio"
    )
