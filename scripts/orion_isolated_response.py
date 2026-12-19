"""Refit a nominated response on its private parameter block, with exact replay."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from autoformalism.research import integrated_forecast
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.staged_topology import content_hash
from scripts import orion_crossfit as joint
from scripts.cross_response import audit, measure, structure
from scripts.orion_crossfit_geometry import Geometry, _cap, _gram, _linear

PROTOCOL = "isolated-response-1"
# Local response recipe, parameter units multiplier. All start at the parent.
SLOTS = (("wave", 0, 1.0), ("wide", 0, 4.0), ("increments", 2, 4.0), ("levels", 3, 4.0))
NUMERIC = (ArithmeticError, RuntimeError, np.linalg.LinAlgError)


class _Target(Geometry):
    """Minimize one measured response under the original contrast and level caps."""

    def __init__(self, engine, reference, anchor, recipe, witness):
        super().__init__(engine, reference, anchor, recipe)
        self.reference = reference
        self.pairs = [
            replace(
                p,
                weight=float(measure.key(p.event) == measure.key(witness)),
                strongest=measure.key(p.event) == measure.key(witness),
            )
            for p in self.pairs
            if p.event["target"] == witness["target"]
        ]
        (self.focus_output,) = [p for p in self.pairs if p.weight]
        # Every other output is held fixed structurally. Do not give any
        # pair an extra heuristic cap for being its driver's largest response.
        self.focus, self.extremes = [], []
        self.window = witness["shape"]["window"]

    def constrain(self, enabled: bool) -> None:
        """Use a short final restoration to seek the prescribed response region."""
        self.focus, self.extremes = [], []
        if enabled:
            p = self.focus_output
            ok = (p.time >= self.window[0]) & (p.time <= self.window[1])
            self.focus = [p]
            self.extremes = [(ok, POLICY["max_relative_peak_error"])]

    def system(self, y, jac=None):
        loss, caps = super().system(y, jac)
        if self.focus:
            p = self.focus_output
            delta = p.delta(y)[:, None]
            if jac is not None:
                delta = np.column_stack((delta, p.delta(jac)))
            delta[:, 0] -= p.observed
            error = delta[p.peak] / p.event["observed"]
            # Reserve ten percent of the pointwise tolerance for curvature.
            extra = []
            for side in (1, -1):
                row = side * error
                row[0] -= 0.9 * POLICY["max_relative_peak_error"]
                extra.append(_linear(row))
            extra.append(
                _cap(_gram(delta / p.event["rms"]), POLICY["max_relative_rmse"] ** 2)
            )
            caps = np.concatenate((caps, extra))
        if jac is not None:
            # A satisfied constant constraint adds no information to the
            # linearized solve. All constraints remain on the actual rollout.
            caps = caps[np.any(caps[:, 1:] != 0, axis=(1, 2)) | (caps[:, 0, 0] > 0)]
        return loss, caps


def _corrections(search, budget: int) -> list[tuple[int, joint.Point]]:
    """Restore at most two late checkpoints, charging even the failed trials."""
    corrections = []
    search.limit = budget
    search.geom.constrain(True)
    try:
        for i in range(len(search.history) - 1, max(len(search.history) - 3, 0), -1):
            if search.info["evaluations"] >= budget:
                break
            trial = search.evaluate(search.history[i].x)
            if not trial or trial.violation <= 1e-9:
                continue
            corrected = search.restore(trial, np.arange(int(search.e.free.sum())))
            if corrected:
                corrections.append((i, corrected))
    finally:
        search.geom.constrain(False)
    return corrections


def _identity(parent: dict, candidate: dict, private: list[str]) -> list[str]:
    """Reject any refit that changed more than the private coefficient block."""
    structure.verify(candidate)
    if any(
        candidate.get(k) != parent.get(k)
        for k in ("spec", "contract", "layout", "guarded")
    ):
        raise ValueError("Refit changed the supplied graph or contract")
    a, b = parent["fit"], candidate["fit"]
    if a["scales"] != b["scales"] or a["rk4_substeps"] != b["rk4_substeps"]:
        raise ValueError("Refit changed scale or rollout resolution")
    changed = sorted(k for k, v in a["parameters"].items() if b["parameters"][k] != v)
    if set(changed) - set(private):
        raise ValueError("Refit changed a frozen parameter")
    return changed


def _fixed_predictions(model: dict, rows: list[dict], target: str) -> dict:
    """Serialize each protected trajectory from an initial-readings-only forecast."""
    predictions = integrated_forecast.predict(
        model, [integrated_forecast.inputs(r) for r in rows]
    )
    fixed = {}
    for name in sorted(set(model["contract"]["targets"]) - {target}):
        traces = []
        for row, forecast in zip(rows, predictions, strict=True):
            values = np.asarray(forecast[name], dtype="<f8")
            if values.shape != (len(row["time"]),) or not np.isfinite(values).all():
                raise ValueError("Missing or invalid protected samples")
            traces.append(values.tobytes())
        fixed[name] = traces
    return fixed


def _check(model, search, entry, reference, witness, private, fixed):
    """Recheck the actual fit, every public guard and all protected samples."""
    index, corrected, point = entry
    info, e = search.info, search.e
    check = {"checkpoint": index, "corrected": corrected, "loss": point.loss}
    info["checks"].append(check)
    candidate, issues = joint._candidate(
        model, e, point, search.geom.reference, search.geom, info, check
    )
    check["violations"] = issues
    if not candidate:
        return None
    changed = _identity(model, candidate, private)
    if _fixed_predictions(candidate, e.train, witness["target"]) != fixed:
        issues.append("non-nominated forecast changed")
        return None
    result = audit.assess(candidate, e.train, model, reference, witness)
    if not result["protected"]:
        issues.extend(result["reasons"])
        return None
    if any(result["max_abs_change"][name] != 0.0 for name in fixed):
        issues.append("non-nominated replay changed")
        return None
    score = result["primary"]["relative_rmse"]
    if score >= witness["relative_rmse"]:
        issues.append("no improvement in nominated response RMSE")
        return None
    check.update(
        exact=True, changed=changed, eligible=result["eligible"], relative_rmse=score
    )
    return (
        not result["eligible"],
        score,
        result["nmse"],
        len(info["checks"]),
    ), candidate


def solve(
    model: dict, rows: list[dict], *, slot: int = 0, max_evaluations: int = 60
) -> dict:
    """One private refit on this complement. Retain the parent for external choice."""
    if type(slot) is not int or not 0 <= slot < len(SLOTS):
        raise ValueError("Invalid slot")
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError("Expected a positive evaluation budget")
    solver._rows(rows, "train")
    e = joint._engine(model, rows)
    name, recipe, multiplier = SLOTS[slot]
    info = dict.fromkeys(
        (
            "evaluations",
            "jacobians",
            "local_solves",
            "local_nonterminal",
            "restorations",
            "guard_rejections",
            "numerical_rejections",
            "domain_rejections",
            "selective_steps",
        ),
        0,
    )
    info.update(
        policy=name,
        checks=[],
        pin=content_hash(
            [PROTOCOL, model["artifact_sha256"], rows, slot, max_evaluations]
        ),
    )

    def finish(status, reason, out=None):
        return {
            "status": status,
            "model": out,
            "slot": slot,
            "reason": reason,
            "fits": int(info["evaluations"] > 0),
            "evaluations": info["evaluations"],
            "max_evaluations": max_evaluations,
            "diagnostics": info,
        }

    reference, curves = audit.baseline(model, rows)
    reference["curves"] = list(curves.values())
    priorities = measure.priorities(reference)
    if not priorities:
        return finish("ineligible", "no clean reversal")
    witness = priorities[0]
    target = witness["target"]
    private = structure.isolated(model, rows, target)
    e.free &= np.array([k in private for k in e.keys], dtype=bool)
    info.update(
        target=target,
        witness=list(measure.key(witness)),
        private=private,
        fixed=sorted(set(e.keys) - set(private)),
        initial_nmse=reference["nmse"],
        initial_relative_rmse=witness["relative_rmse"],
    )
    if not e.free.any():
        return finish("ineligible", "no isolated coordinates")
    try:
        fixed = _fixed_predictions(model, rows, target)
        info["protected_samples"] = {
            key: sum(len(v) // 8 for v in values) for key, values in fixed.items()
        }
        anchor = e.replay({"parameters": model["fit"]["parameters"]})
        if not anchor:
            return finish("ineligible", "seed did not admit a training replay")
        ref = joint.fitting._describe(e, *anchor)
        y0 = joint._predictions(anchor[1], e.names)
        geom = _Target(e, ref, y0, recipe, witness)
        info["initial_fine_loss"] = float(geom.system(y0)[0][0, 0])
        reserve = min(10, max_evaluations // 6)
        search = joint._Search(e, ref, geom, recipe, max_evaluations - reserve, info)
        search.units *= multiplier
    except ValueError as exc:
        return finish("ineligible", str(exc))
    except NUMERIC as exc:
        return finish("unresolved", str(exc))
    corrections = []
    try:
        info["stop"] = search.run()
        info["wave_evaluations"] = info["evaluations"]
        corrections = _corrections(search, max_evaluations)
    except NUMERIC as exc:
        info["stop"] = str(exc)
    info["accepted_losses"] = [p.loss for p in search.history]
    candidates = [(i, True, p) for i, p in corrections]
    n = len(search.history) - 1
    for i in sorted({n, n - 1, (n + 1) // 2}, reverse=True):
        if i > 0:
            candidates.append((i, False, search.history[i]))
    verified = []
    for entry in candidates[:3]:
        try:
            choice = _check(model, search, entry, reference, witness, private, fixed)
        except NUMERIC as exc:
            info["checks"][-1]["violations"] = [str(exc)]
            continue
        if choice:
            verified.append(choice)
    if not verified:
        return finish("unresolved", "no safe improved checkpoint")
    rank, out = min(verified, key=lambda x: x[0])
    info.update(selected_check=rank[-1] - 1, eligible=not rank[0])
    return finish("fitted", "replayed isolated checkpoint", out)
