"""Refine one nominated response using only its private continuous coefficients."""

from __future__ import annotations

import numpy as np

from autoformalism.research import response_shape
from autoformalism.staged_topology import content_hash
from scripts import orion_crossfit as joint
from scripts import orion_isolated_response as isolated
from scripts.cross_response import audit, isolation, measure, structure
from scripts.orion_crossfit_geometry import Geometry, Pair, _cap, _gram, _linear

PROTOCOL = "private-shape-refinement-1"
SLOTS = ("guarded_landmarks", "late_recovery")


def _landmarks(truth: np.ndarray) -> tuple[int | None, int | None, int | None]:
    """Locate only the opposite excursion following the measured peak."""
    half, cross = response_shape._recovery(truth)
    opposite = None if cross is None else cross + int(np.argmin(truth[cross:]))
    return half, cross, opposite


def _features(pair: Pair, delta: np.ndarray) -> np.ndarray:
    """Linear residuals at fixed observed landmarks, also applied to tangents.

    Use the signed observed extremum as the unit. A half-recovery error
    compares the interpolated prediction to half its own value at the
    measured peak time. This separates recovery from an overall gain error.
    """
    height = pair.observed[pair.peak]
    truth = pair.observed / height
    err = delta / height
    err[:, 0] -= truth
    top = pair.peak
    features = [err[top]]
    half, reversal, opposite = _landmarks(truth)
    for index, level in ((half, 0.5), (reversal, 0.0)):
        if index is None:
            continue
        # The first crossing brackets the level even on a nonuniform grid.
        prev = index - 1
        fraction = (truth[prev] - level) / (truth[prev] - truth[index])
        crossing = (1 - fraction) * err[prev] + fraction * err[index]
        features.append(crossing - level * err[top])
    if opposite is not None:
        features.append(err[opposite])
    # Match changes across the two shoulders of the dominant excursion.
    # The time spans are fixed by the observed signal, never by the iterate.
    left = np.flatnonzero(truth[:top] <= 0.5)
    if left.size:
        features.append(err[top] - err[left[-1]])
    if half is not None and left.size:
        features.append(err[half] - err[left[-1]])
    return np.stack(features)


class _Shape(isolated._Target):
    """Keep all parent limits, adding a smooth metric on response shape."""

    def __init__(self, engine, reference, anchor, slot, witness):
        super().__init__(engine, reference, anchor, 0, witness)
        self.late = bool(slot)
        self.margins = {}
        p = self.focus_output
        self.height = p.observed[p.peak]
        self.truth = p.observed / self.height
        self.landmarks = _landmarks(self.truth)

    def protect(self, seed_y: np.ndarray) -> None:
        """Protect a qualifying seed's timing, waveform and selected landmarks."""
        self.constrain(True)
        p = self.focus_output
        observed, seed = self.truth, p.delta(seed_y) / self.height
        self.wave_limit = float(np.mean((seed - observed) ** 2)) + measure.TOL**2
        ok, tol = self.extremes[0]
        distance = abs(p.time - p.time[p.peak])
        ok &= distance <= distance[np.argmax(abs(seed))]
        indices = {p.peak}
        if self.late:
            tol = min(tol, abs(seed.max() - 1) + measure.TOL)
        else:
            indices.update(k for k in self.landmarks if k is not None)
        self.extremes = [(ok, tol)]
        for i in sorted(indices):
            self.margins[i] = abs(seed[i] - observed[i]) + measure.TOL

    def system(self, y, jac=None):
        # A qualified start can be right at the allowed pointwise error.
        # Replace the isolated solver's stricter restoration goal with this
        # checkpoint's actual caps. Keep all original level and contrast limits.
        if self.margins:
            loss, caps = Geometry.system(self, y, jac)
        else:
            loss, caps = super().system(y, jac)
        p = self.focus_output
        delta = p.delta(y)[:, None]
        if jac is not None:
            delta = np.column_stack((delta, p.delta(jac)))
        loss += 0.5 * _gram(_features(p, delta))
        error = delta / self.height
        error[:, 0] -= self.truth
        if self.late:
            _, cross, opposite = self.landmarks
            if cross is None:
                loss += _gram(error[p.peak :])
            else:
                loss += _gram(error[[cross, opposite]])
        if self.margins:
            limits = [_cap(_gram(error), self.wave_limit)]
            for i, margin in self.margins.items():
                for sign in (-1, 1):
                    row = sign * error[i]
                    row[0] -= margin
                    limits.append(_linear(row))
            caps = np.concatenate((caps, limits))
            if jac is not None:
                active = np.any(caps[:, 1:] != 0, axis=(1, 2))
                caps = caps[active | (caps[:, 0, 0] > 0)]
        if not np.isfinite(loss).all() or not np.isfinite(caps).all():
            raise ArithmeticError("Nonfinite landmark residual")
        return loss, caps


def _start(model, start, rows, reference, witness, private, fixed):
    """A checkpoint changes the point of departure, never the guard reference."""
    if start is None or start == model:
        return model, False
    isolated._identity(model, start, private)
    if not isolation.unchanged_except(model, start, private):
        raise ValueError("Checkpoint changed the authorized coefficients")
    report = audit.assess(start, rows, model, reference, witness)
    target = witness["target"]
    if (
        not report["protected"]
        or not isolation.verify(model, start, report, target)["passed"]
    ):
        raise ValueError("Checkpoint failed original protections")
    if isolated._fixed_predictions(start, rows, target) != fixed:
        raise ValueError("Checkpoint changed a protected sample")
    return start, report["eligible"]


def solve(
    model: dict,
    rows: list[dict],
    *,
    start: dict | None = None,
    slot: int = 0,
    max_evaluations: int = 60,
) -> dict:
    """Return one replayed candidate or an explicit abstention for this slot."""
    if type(slot) is not int or not 0 <= slot < len(SLOTS):
        raise ValueError("Invalid slot")
    if type(max_evaluations) is not int or not 1 <= max_evaluations <= 60:
        raise ValueError("Expected an evaluation budget between 1 and 60")
    joint.solver._rows(rows, "train")
    e = joint._engine(model, rows)
    if start is not None:
        structure.verify(start)
    seed_hash = (model if start is None else start)["artifact_sha256"]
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
        policy=SLOTS[slot],
        checks=[],
        start=seed_hash,
        pin=content_hash(
            [PROTOCOL, model["artifact_sha256"], seed_hash, rows, slot, max_evaluations]
        ),
    )

    def finish(status, reason, out=None):
        return {
            "status": status,
            "model": out,
            "slot": slot,
            "fits": int(info["evaluations"] > 0),
            "evaluations": info["evaluations"],
            "max_evaluations": max_evaluations,
            "reason": reason,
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
    if model.get("guarded") and "unspecified" in e.contract["target_domains"].values():
        return finish("ineligible", "unsupported interval domain")
    fixed = isolated._fixed_predictions(model, rows, target)
    info["protected_samples"] = {
        k: sum(len(t) // 8 for t in v) for k, v in fixed.items()
    }
    seed, qualified = _start(model, start, rows, reference, witness, private, fixed)
    info["start_eligible"] = qualified
    try:
        anchor = e.replay({"parameters": model["fit"]["parameters"]})
        if not anchor:
            return finish("ineligible", "parent replay unavailable")
        ref = joint.fitting._describe(e, *anchor)
        y0 = joint._predictions(anchor[1], e.names)
        geom = _Shape(e, ref, y0, slot, witness)
        initial = e.vector(seed["fit"]["parameters"])
        seed_y = y0
        if seed is not model:
            replay = e.replay({"parameters": seed["fit"]["parameters"]})
            if not replay:
                return finish("ineligible", "checkpoint replay unavailable")
            seed_y = joint._predictions(replay[1], e.names)
        if qualified:
            geom.protect(seed_y)
        info["initial_fine_loss"] = float(geom.system(seed_y)[0][0, 0])
        reserve = 0 if qualified else min(10, max_evaluations // 6)
        search = joint._Search(e, ref, geom, 0, max_evaluations - reserve, info)
        search.initial = initial
        search.units = 4 * np.maximum(search.units, abs(initial))
    except isolated.NUMERIC as exc:
        return finish("unresolved", str(exc))
    corrections = []
    try:
        info["stop"] = search.run()
        info["wave_evaluations"] = info["evaluations"]
        if reserve:
            corrections = isolated._corrections(search, max_evaluations)
    except isolated.NUMERIC as exc:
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
            choice = isolated._check(
                model, search, entry, reference, witness, private, fixed
            )
        except isolated.NUMERIC as exc:
            info["checks"][-1]["violations"] = [str(exc)]
            continue
        if choice:
            rank, candidate = choice
            check = info["checks"][-1]
            verified.append(((rank[0], check["fine_loss"], *rank[1:]), candidate))
    if not verified:
        return finish("unresolved", "no safe improved checkpoint")
    rank, out = min(verified, key=lambda x: x[0])
    info.update(selected_check=rank[-1] - 1, eligible=not rank[0])
    return finish("fitted", "replayed private shape refinement", out)
