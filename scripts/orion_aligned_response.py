"""Matched control for the paired-response solver's event-by-output limits.

Only the cell ceilings change. The caller supplies fine-grid training reports
in commitment order, ending with the checkpoint evaluated at zero. During
fitting we predict changes in those losses on the cheaper grid. Independent
admission on the two audit grids remains mandatory.

The sealed solver has no injection point for new caps. Mirror its control
loop here and use its original numerical kernels without modifying globals.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from autoformalism.research import fit_protection
from scripts import orion_response_fit as base
from scripts.orion_coupled_fit import Evaluator, _Panel


def _cells(panel: _Panel, report: dict) -> np.ndarray:
    """Read a loss table in callback order, checking the training scope."""
    names = set(panel.targets)
    events = report.get("events") if isinstance(report, dict) else None
    if (
        not isinstance(events, dict)
        or set(events) != set(panel.ids)
        or not isinstance(report.get("per_target"), dict)
        or set(report["per_target"]) != names
        or any(not isinstance(e, dict) or set(e) != names for e in events.values())
    ):
        raise ValueError("Anchor must cover exactly the training events and targets")
    metrics = [*events.values(), report["per_target"]]
    if any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0
        for x in [report.get("nmse"), *(v for row in metrics for v in row.values())]
    ):
        raise ValueError("Expected nonnegative anchor losses")
    cells = np.array([[events[i][j] for j in panel.targets] for i in panel.ids], float)
    summary = np.array(
        [report["per_target"][j] for j in panel.targets] + [report["nmse"]]
    )
    if (
        not np.isfinite(cells).all()
        or not np.isfinite(summary).all()
        or not np.allclose(
            np.r_[cells.mean(axis=0), cells.mean()], summary, rtol=1e-12, atol=1e-15
        )
    ):
        raise ValueError("Nonfinite or inconsistent anchor losses")
    return cells


def _headroom(panel: _Panel, references: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Intersect every earlier cell cap and output maximum, including ties.

    Bounding *every* cell by the old maximum also prevents a new worst event
    from overtaking it. The 10% target and event mean limits follow by averaging
    the cell limits. Reserve half the external numerical tolerance for replay.
    """
    if not isinstance(references, list) or not references:
        raise ValueError("Require committed reports ending with the current model")
    ceiling = np.full((len(panel.ids), len(panel.targets)), np.inf)
    for report in references:
        values = _cells(panel, report)
        if (values > ceiling + fit_protection.ROUND_OFF).any():
            raise ValueError("Anchor exceeds a previous event or output limit")
        limits = fit_protection.limits(report)["events"]
        caps = [[limits[i][j] for j in panel.targets] for i in panel.ids]
        ceiling = np.minimum(ceiling, np.minimum(caps, values.max(axis=0)))
    return values, np.maximum(0.0, ceiling - values + fit_protection.ROUND_OFF / 2)


def solve(
    rows: list[dict],
    targets: list[str],
    evaluate: Evaluator,
    *,
    focus: dict,
    references: list[dict],
    limit: int = 36,
) -> dict:
    """Suggest at most three evaluated displacements under inherited limits.

    The callback, objective, local quadratic solver, backtracking and retention
    order follow orion_response_fit.solve. Fit-grid success only describes the
    nominated contrast. It certifies neither optimality nor external admission.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Need a positive evaluation budget")
    limit = min(limit, 36)
    panel = _Panel(rows, targets)
    origin, room = _headroom(panel, references)
    calls = 0
    rejected = Counter()
    info = {
        "policy": "aligned_paired_response",
        "limit": limit,
        "anchors": len(references),
    }
    history, kept = [], []

    def finish(reason: str) -> dict:
        scores = [s for _, s in kept]
        resolved = any(
            s["relative_rmse"] <= base.WAVE and s["relative_peak_error"] <= base.EXTREME
            for s in scores
        )
        return {
            "calls": calls,
            "checkpoints": [z.tolist() for z, _ in kept],
            "diagnostics": {
                **info,
                "stop": reason,
                "response": "fit_grid_adequate" if resolved else "unresolved",
                "accepted_steps": len(history),
                "rejected": dict(rejected),
                "scores": scores,
            },
        }

    if not np.all(np.isfinite(panel.sd) & (panel.sd > 0)):
        return finish("undefined_normalization")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            pairs = base._pairs(panel, rows, focus)
            levels = base._levels(panel)
    except ArithmeticError:
        return finish("invalid_observed_contrast")
    weight = 0.0

    def run(z: np.ndarray | None) -> base._Trial | None:
        nonlocal calls, weight
        if calls >= limit:
            raise RuntimeError("Exceeded rollout allowance")
        calls += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                values = evaluate(None if z is None else z.copy())
                trial = base._trial(panel, pairs, levels, z, values)
                p = trial.point
                if z is None:
                    weight = 0.02 * trial.risk / max(1e-12, p.mean)
                p.loss = (
                    trial.wave[0] / base.WAVE**2
                    + base._square(trial.peak[:1])[0] / base.EXTREME**2
                    + weight * p.loss
                )
                if not np.isfinite(p.loss).all() or not np.isfinite(trial.risk):
                    raise ArithmeticError("Nonfinite objective")
                return trial
        except ArithmeticError:
            rejected["arithmetic"] += 1
            return None

    ref = run(None)
    if ref is None:
        return finish("invalid_origin")
    info.update(
        reference=ref.report(),
        variables=len(ref.point.z),
        landmark_levels=len(levels),
        responses=len(pairs),
    )
    if not len(ref.point.z) or ref.risk <= 1e-12:
        return finish(
            "no_variables" if not len(ref.point.z) else "no_direction_required"
        )

    # Transfer remaining headroom. An origin below the fine-grid error must
    # not spend that difference as slack.
    caps = base._bounds(ref)
    cells = ref.point.cells[:, :, 0, 0]
    local = caps[: cells.size].reshape(cells.shape)
    info.update(
        tightened_cells=int(np.sum(cells + room < local)),
        max_origin_gap=float(np.max(abs(cells - origin))),
    )
    np.minimum(local, cells + room, out=local)
    if np.any(local <= 0):
        # The inherited quadratic step divides by the cap to scale constraints.
        return finish("unresolved_zero_ceiling")

    def eligible(t: base._Trial) -> bool:
        return bool(
            t.risk < ref.risk - max(1e-12, 1e-9 * ref.risk)
            and t.point.cost < ref.point.cost
            and t.point.misses <= ref.point.misses
            and t.point.retained >= ref.point.retained
            and np.all(base._matrices(t)[:, 0, 0] <= caps)
            and np.all(t.peak[ref.peak[:, 0] > -1, 0] > -1)
        )

    current = ref
    radius = 1.0
    reason = "budget"
    while calls < limit:
        budget = limit - 2 if limit >= 6 and history else limit
        if calls >= budget:
            break
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                step = base._step(current, caps, radius)
        except (ArithmeticError, np.linalg.LinAlgError):
            reason = "unresolved_quadratic"
            break
        if not np.isfinite(step).all():
            reason = "unresolved_quadratic"
            break
        p = current.point
        accepted = False
        for _ in range(10):
            z = np.clip(p.z + step, -1, 1)
            change = np.r_[1, z - p.z]
            with np.errstate(over="ignore", invalid="ignore"):
                expected = p.cost - float(change @ p.loss @ change)
            if (
                calls >= budget
                or not np.any(z)
                or not np.isfinite(expected)
                or expected <= max(1e-14, 1e-10 * p.cost)
            ):
                break
            trial = run(z)
            if trial is not None:
                gain = p.cost - trial.point.cost
                if not eligible(trial):
                    rejected["protection_or_no_gain"] += 1
                elif trial.risk < current.risk and gain > 1e-4 * expected:
                    history.append((trial.point.z, trial.report()))
                    current = trial
                    radius = (
                        min(1.0, radius * 1.5) if gain > 0.7 * expected else radius / 2
                    )
                    accepted = True
                    break
                else:
                    rejected["objective"] += 1
            step *= 0.5
        if not accepted or current.risk <= 1e-12:
            if calls < budget:
                reason = "small_residual" if accepted else "no_verified_step"
            break

    if history:
        kept.append(history[-1])
        for fraction in (0.5, 0.125):
            if calls >= limit:
                break
            z = current.point.z * fraction
            if not np.any(z):
                continue
            trial = run(z)
            if trial is not None:
                if eligible(trial):
                    kept.append((z, trial.report()))
                else:
                    rejected["contraction"] += 1
        for z, report in reversed(history[:-1]):
            if len(kept) == 3:
                break
            if all(np.max(abs(z - v)) > 1e-3 * np.max(abs(z)) for v, _ in kept):
                kept.append((z, report))
        kept.sort(key=lambda x: x[1]["response_loss"])
    return finish(reason)
