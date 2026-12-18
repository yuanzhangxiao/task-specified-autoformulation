"""Paired-response adapter for equation refitting on a single training lock."""

from __future__ import annotations

import numpy as np

from autoformalism.research import coupled_blocks
from autoformalism.research import equation_sensitivity as sensitivity
from autoformalism.staged_topology import content_hash
from scripts import check_coupled_refits as audit
from scripts import coupled_refit as solver
from scripts.run_public_cstr_discovery import checkpoint


class Focused(solver.BlockSearch):
    """Optimize one output. Keep every individual event guard."""

    def __init__(self, packet, original, evidence, keys, focus, budget):
        self.focus = focus
        super().__init__(packet, original, evidence, keys, "levels", budget)
        self.index = self.e.names.index(focus)

    def _objective(self, errors):
        return solver._mean_levels(errors[self.index : self.index + 1], self.regions)


def directional_gap(search, errors):
    """Check two interior directions plus inward probes at active bounds."""
    d = errors[..., 1:]
    scale = np.maximum(1.0, np.sqrt(np.mean(d**2, axis=(0, 1))))
    steps = (1e-5, 1e-6, 1e-7, 1e-8)
    gaps = [0.0] * len(steps)
    interior = np.minimum(-search.lo, search.hi) >= steps[0] / scale
    directions = []
    if interior.any():
        for i in (1, 2):
            directions.append(
                (
                    np.sin(np.arange(1, len(search.names) + 1) * i) * interior / scale,
                    (-1, 1),
                )
            )
    for k in np.flatnonzero(~interior):
        delta = np.zeros(len(search.names))
        sign = 1 if search.hi[k] >= -search.lo[k] else -1
        if max(search.hi[k], -search.lo[k]) < steps[0] / scale[k]:
            return None
        delta[k] = sign / scale[k]
        directions.append((delta, (1,)))
    for delta, sides in directions:
        tangent = d @ delta
        for j, h in enumerate(steps):
            for sign in sides:
                try:
                    probe = search.evaluate(sign * h * delta)[0][..., 0]
                except (ArithmeticError, RuntimeError, TimeoutError):
                    return None
                diff = (probe - errors[..., 0]) / (sign * h)
                error = np.max(abs(tangent - diff) / (1 + abs(tangent)))
                if not np.isfinite(error):
                    return None
                gaps[j] = max(gaps[j], float(error))
    return gaps


def screen(packet, original, evidence, advice):
    """Use the same lock, response guards and signs as the paired optimizer."""
    e = solver.refit_feedback.engine_for(packet)
    free = [k for k, f in zip(e.keys, e.free, strict=True) if f]
    selection = coupled_blocks.select(packet["spec"], packet["fit"], free, advice)
    if selection["status"] != "selected":
        return {"status": "withheld", "reason": selection["reason"]}
    search = solver.BlockSearch(
        packet, original, evidence, free, "levels", budget=20 + 4 * len(free)
    )
    errors, _, matrix = search.evaluate(np.zeros(len(free)), True)
    if (
        np.max(abs(search.reference[..., 0] - errors[..., 0])) > 1e-10
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("Mismatched sensitivity replay")
    if np.min(matrix[1:, 0]) < 0:
        return {"status": "withheld", "reason": "Infeasible reference"}
    gap = directional_gap(search, errors)
    if gap is None or max(gap[-2:]) > 1e-4:
        return {"status": "withheld", "reason": "Unresolved derivative", "gap": gap}
    focus, events, metrics = sensitivity.levels(
        errors, e.names, search.now.events, exclude=[evidence["selection"]["on"]]
    )
    # Add on-minus-off residuals, not just the first derivative of their losses.
    # Full margins, extrema, and sign checks remain in the replay.
    for key, j, a, b, _, phases in search.now.regions:
        diff = errors[j, a] - errors[j, b]
        metrics.append(sensitivity.Objective(key + "/waveform", diff))
        metrics.extend(
            sensitivity.Objective(key + "/" + k, diff[v]) for k, v in phases.items()
        )
    result = sensitivity.rank(
        packet["spec"],
        packet["fit"],
        free,
        metrics,
        search.lo,
        search.hi,
        base=selection["blocks"]["coupled"],
        slacks=matrix[1:],
    )
    return result | {
        "gap": gap,
        "focus": focus,
        "events": events,
        "selection": selection,
    }


def arms(result):
    """Include every proper subset to test whether joint release is necessary."""
    if result["status"] != "nominated":
        return {}
    selected = result["chosen"]["add"]
    return {
        "arm-" + str(i): row
        for i, row in enumerate(result["trials"])
        if all(group in selected for group in row["add"])
    }


def interpret(study: dict, attempts: dict) -> dict:
    """Compare worst joint to best comparator only when both terminals qualify."""
    controls = arms(study)
    if not controls:
        return {"status": study["status"]}
    if controls.keys() != attempts.keys():
        raise ValueError("Incomplete ablation comparison")
    joint = next(k for k, t in controls.items() if t == study["chosen"])
    base = next(k for k, t in controls.items() if not t["add"])
    verified = {k: v["scores"] for k, v in attempts.items() if v["agreement"]}
    if any(
        len(scores) != 2 or not all(np.isfinite(x) and x >= 0 for x in scores)
        for scores in verified.values()
    ):
        raise ValueError("Missing replay scores")
    result = {
        "add": controls[joint]["add"],
        "joint": joint,
        "unresolved": sorted(controls.keys() - verified.keys()),
        "threshold": study["threshold"],
        "change_locked_decision": False,
    }
    if joint not in verified or base not in verified:
        return result | {"status": "refit_unresolved"}
    worst = max(verified[joint])
    margins = {k: min(values) - worst for k, values in verified.items() if k != joint}
    result.update(margins=margins, against_anchor=study["loss"] - worst)
    if min(margins[base], result["against_anchor"]) <= study["threshold"]:
        status = "no_confirmed_gain"
    elif result["unresolved"]:
        status = "gain_over_base_subset_unresolved"
    elif min(margins.values()) <= study["threshold"]:
        status = "gain_over_base_only"
    else:
        status = "gain_over_all_tested_subsets"
    return result | {"status": status}


def solve(job):
    folder, pin, packet, original, evidence, focus, arm, keys, budget, start = job
    key = content_hash([pin, focus, arm, keys, budget, start])
    return checkpoint(
        folder,
        f"{arm}-{start}",
        key,
        lambda: solver.optimize(
            Focused(packet, original, evidence, keys, focus, budget), start
        ),
    )


def inspect(job):
    folder, pin, packet, original, evidence, focus, arm, keys, budget, shots = job

    def replay():
        e = solver.refit_feedback.engine_for(packet)
        limits = solver.anchors(e, evidence, original["curves"], packet["curves"])
        rows = []
        for start, shot in enumerate(shots):
            audit._validate(shot, keys, budget, packet["fit"]["parameters"], start)
            rows.append(
                audit._audit(
                    e, packet, original, evidence, limits, "levels", shot, focus=focus
                )
            )
        return {
            "agreement": audit.protected_response._agreed(rows, budget),
            "attempts": rows,
        }

    return checkpoint(
        folder,
        arm + "-replay",
        content_hash([pin, focus, arm, keys, budget, shots]),
        replay,
    )
