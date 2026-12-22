"""Bounded refit of nominated training features, without changing the graph.

The local least-squares model guides steps. Only the existing discrete trace
tests count a hit. The caller must still check independent grids and domains.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from autoformalism.research.fitting_features import _floor
from scripts import orion_aligned_response as aligned
from scripts import orion_response_fit as base
from scripts.orion_coupled_fit import Evaluator, _Panel
from scripts.protected_rehearsal import shapes

_Key = tuple[int, int, str]


def _trace(panel: _Panel, pred: np.ndarray) -> dict[_Key, dict]:
    """Keep the exact feature identity, including polarity and event."""
    result = {}
    for i, s in enumerate(panel.slices):
        for j, sd in enumerate(panel.sd):
            tests = shapes.trace(panel.times[i], panel.obs[s, j], pred[s, j], sd)
            result.update({(i, j, k): v for k, v in tests.items()})
    return result


def _nominations(panel, focus, references):
    """Bind requested misses and prior successes to measured features."""
    expected = _trace(panel, panel.obs)
    if not isinstance(focus, list) or not focus:
        raise ValueError("Need a nonempty list of failed features")
    keys = set()
    for record in focus:
        if not isinstance(record, dict):
            raise ValueError("Invalid feature")
        i, j, k = (record.get(f) for f in ("row", "output", "key"))
        if (
            type(i) is not int
            or type(j) is not int
            or not isinstance(k, str)
            or (i, j, k) not in expected
            or (i, j, k) in keys
        ):
            raise ValueError("Unknown or duplicate training feature")
        keys.add((i, j, k))
    protected = set()
    for anchor in references:
        if "shapes" not in anchor:
            continue
        actual = {
            (a["row"], a["output"], k): v
            for a in anchor["shapes"]
            for k, v in a["tests"].items()
        }
        if actual.keys() != expected.keys() or any(
            v["observed"] != expected[key]["observed"]
            or v.get("tolerance") != expected[key].get("tolerance")
            for key, v in actual.items()
        ):
            raise ValueError("Stale measured features")
        protected.update(key for key, v in actual.items() if v["ok"])
    if protected & keys:
        raise ValueError("Nominated a protected success")
    groups = {}
    for i, j, key in sorted(keys):
        groups.setdefault((i, j), []).append(key)
    return groups, protected


def _contrasts(panel, references):
    """Bind the reported comparisons even for callbacks without input columns."""
    records = {}
    for ref in references:
        for p in ref.get("contrasts", {}).get("pairs", []):
            if not p["informative"]:
                continue
            key = (p["on"], p["off"], p["target"], p["start"])
            records.setdefault(key, []).append(p)
    pairs, safe, signed, rare = [], [], [], []
    for group in records.values():
        # Bind observations and interval separately for each supplied schedule.
        # With no schedule columns _pairs returns the requested target first.
        pairs.append(base._pairs(panel, [], group[-1])[0])
        safe.append(any(p["adequate"] for p in group))
        signed.append(any(p["sign_ok"] for p in group))
        rare.append(
            min(
                (
                    abs(p["predicted"] / p["observed"] - 1) + 0.009
                    for p in group
                    if p["adequate"] and p["mandatory"]
                ),
                default=np.inf,
            )
        )
    return pairs, (np.array(safe, bool), np.array(signed, bool), np.array(rare))


def _residual(a, value, scale):
    """Residual and its derivatives in the same units."""
    row = a.copy()
    row[0] -= value
    return row / scale


def _clock(t, y, a, i, width, polarity, floor, lo, hi):
    """Fit both shoulders and penalize the strongest competing extremum.

    Time argmax is locally constant. Height differences still have derivatives
    and avoid turning a vertical offset into a spurious timing correction.
    """
    left = max(lo, min(i - 1, int(np.searchsorted(t, t[i] - width, side="right")) - 1))
    right = min(hi, max(i + 1, int(np.searchsorted(t, t[i] + width))))
    rows = []
    for j in (left, right):
        gap = y[i] - y[j]
        rows.append(_residual(a[i] - a[j], gap, max(floor, abs(gap))))
    # A local turn need not exceed an unrelated earlier peak. Compare only
    # measured subordinates, including nearby samples to break a simulated tie.
    indices = np.arange(lo, hi + 1)
    rivals = indices[polarity * (y[i] - y[indices]) > 0]
    hinge = np.zeros(a.shape[1])
    if len(rivals):
        margin = 0.5 * polarity * (y[i] - y[rivals])
        score = polarity * (a[rivals, 0] - a[i, 0]) + margin
        k = int(score.argmax())
        if score[k] > 0:
            hinge = _residual(
                polarity * (a[rivals[k]] - a[i]),
                -margin[k],
                max(floor, 0.1 * np.ptp(y)),
            )
    return [*rows, hinge]


def _errors(t, y, a, sd, tests, key):
    """Local residuals for one feature. Column zero is the actual residual."""
    item = tests[key]
    if key == "end":
        return [_residual(a[-1], y[-1], item["tolerance"])]
    label, kind = key.split("_", 1)
    sign = 1 if label == "high" else -1
    i = int(np.argmax(sign * y))
    if kind in ("level", "extreme"):
        j = i if kind == "level" else int(np.argmax(sign * a[:, 0]))
        return [_residual(a[j], y[i], item["tolerance"])]
    floor = _floor(t, y, sd)
    if kind == "time":
        return _clock(t, y, a, i, item["tolerance"], sign, floor, 0, len(t) - 1)

    turns = [tests[f"{label}_turn{k}"] for k in (1, 2, 3)]
    anchors = [int(np.searchsorted(t, v["observed"])) for v in turns]
    left, mid, right = anchors

    def timing(k):
        return _clock(
            t,
            y,
            a,
            anchors[k],
            turns[k]["tolerance"],
            -sign if k == 1 else sign,
            floor,
            left if k == 1 else 0,
            (mid, right, len(t) - 1)[k],
        )

    def depth(indices, k):
        size = sign * (y[anchors[k]] - y[mid])
        return _residual(sign * (a[indices[k]] - a[indices[1]]), size, size)

    if kind.startswith("swing"):
        return [depth(anchors, 0 if kind.endswith("first") else 2)]
    if turns[0]["predicted"] is None:
        # No own clock yet. Require evidence for both swings and all three
        # turns, including a rise into the first peak, on the observed clock.
        return [
            depth(anchors, 0),
            depth(anchors, 2),
            *timing(0),
            *timing(1),
            *timing(2),
        ]
    if kind.startswith("turn"):
        return timing(int(kind[-1]) - 1)
    own = [int(np.searchsorted(t, v["predicted"])) for v in turns]
    return [depth(own, 0 if kind.endswith("first") else 2)]


@dataclass
class _Fit:
    trial: base._Trial
    passed: set[_Key]
    complete: int
    hits: int
    loss: float

    def report(self):
        return self.trial.point.report() | {
            "complete_cells": self.complete,
            "hits": self.hits,
            "feature_loss": self.loss,
        }

    def rank(self):
        return (
            -self.complete,
            -self.hits,
            self.trial.point.cost,
            self.trial.point.mean,
        )


def _measure(panel, groups, pairs, levels, z, values, weight):
    """Re-detect turns and relinearize on each actual trajectory."""
    if pairs:
        trial = base._trial(panel, pairs, levels, z, values)
    else:
        point = panel.point(z, values, slot=0)
        d = len(point.z) + 1
        trial = base._Trial(
            point, np.empty((0, d, d)), np.empty((0, d)), np.empty((0, d))
        )
    pred, jac = (np.asarray(v, float) for v in values)
    a = np.concatenate((pred[:, :, None], jac), axis=2)
    if not pairs:
        trial.levels = np.array(
            [_residual(a[i, j], panel.obs[i, j], cap) for i, j, cap in levels]
        ).reshape(-1, d)
    tests = _trace(panel, pred)
    passed = {k for k, v in tests.items() if v["ok"]}
    p = trial.point
    gram = np.zeros_like(p.loss)
    by_cell = {}
    for (i, j, k), item in tests.items():
        by_cell.setdefault((i, j), {})[k] = item
    complete = hits = 0
    for (i, j), keys in groups.items():
        s = panel.slices[i]
        good = sum((i, j, k) in passed for k in keys)
        hits += good
        complete += int(good == len(keys))
        # Multiple missing turns in one trace still have one cell's weight.
        for k in keys:
            r = np.stack(
                _errors(
                    panel.times[i],
                    panel.obs[s, j],
                    a[s, j],
                    panel.sd[j],
                    by_cell[i, j],
                    k,
                )
            )
            gram += (r.T @ r) / (len(r) * len(keys) * len(groups))
    loss = float(gram[0, 0])
    if weight is None:
        weight = 0.02 * loss / max(1e-12, p.mean)
    p.loss = gram + weight * p.loss
    if not np.isfinite(p.loss).all() or not np.isfinite(trial.levels).all():
        raise ArithmeticError("Unusable feature objective")
    return _Fit(trial, passed, complete, hits, loss), weight


def _ceilings(ref, room, prior):
    """Use inherited per-output worst-event limits and reserve replay slack."""
    t = ref.trial
    cells = t.point.cells[:, :, 0, 0]
    caps = np.minimum(cells + room, 1.08 * cells + 1e-8)
    mean = t.point.mean
    safe, signed, rare = prior
    wave = np.sqrt(t.wave[:, 0, 0])
    peak = abs(t.peak[:, 0])
    safe = safe | ((wave <= base.WAVE) & (peak <= base.EXTREME))
    ratio = 1 + t.peak[:, 0]
    return np.r_[
        caps.ravel(),
        mean + min(0.005 * mean, 1e-4) + 1e-10,
        np.where(safe, np.minimum(base.WAVE, wave + 0.025) ** 2, np.inf),
        np.where(
            safe, np.minimum(np.minimum(base.EXTREME, peak + 0.009), rare) ** 2, np.inf
        ),
        np.where(signed | (ratio > 0), 1 - np.clip(0.5 * ratio, 1e-12, 0.01), np.inf),
        np.where(abs(t.levels[:, 0]) <= 1, 1.0, np.inf),
    ]


def solve(
    rows: list[dict],
    targets: list[str],
    evaluate: Evaluator,
    *,
    focus: list[dict],
    references: list[dict],
    limit: int = 36,
) -> dict:
    """Return up to three independently evaluated training displacements.

    The callback uses the same normalized coordinates and training order as
    orion_aligned_response. No saved values are used in place of a rollout.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Need a positive evaluation budget")
    limit = min(36, limit)
    panel = _Panel(rows, targets)
    origin, room = aligned._headroom(panel, references)
    calls = 0
    rejected = Counter()
    info = {
        "policy": "protected_feature_refit",
        "limit": limit,
        "anchors": len(references),
    }
    kept = []
    accepted = 0

    def finish(reason):
        hits = max((v.hits for v in kept), default=0)
        return {
            "calls": calls,
            "checkpoints": [v.trial.point.z.tolist() for v in kept],
            "diagnostics": info
            | {
                "stop": reason,
                "accepted_steps": accepted,
                "response": "fit_grid_adequate" if hits == len(focus) else "unresolved",
                "rejected": dict(rejected),
                "scores": [v.report() for v in kept],
            },
        }

    if not np.all(np.isfinite(panel.sd) & (panel.sd > 0)):
        return finish("undefined_normalization")
    # Match the independent single-channel reduction used by the reviewer.
    panel.sd = np.array([panel.obs[:, j].copy().std() for j in range(len(targets))])
    groups, protected = _nominations(panel, focus, references)
    pairs, prior = _contrasts(panel, references)
    levels = base._levels(panel)
    weight = None

    def run(z):
        nonlocal calls, weight
        if calls >= limit:
            raise RuntimeError("Exceeded rollout allowance")
        calls += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                values = evaluate(None if z is None else z.copy())
                result, weight = _measure(
                    panel, groups, pairs, levels, z, values, weight
                )
                return result
        except ArithmeticError:
            rejected["arithmetic"] += 1
            return None

    ref = run(None)
    if ref is None:
        return finish("invalid_origin")
    protected.update(ref.passed)
    point = ref.trial.point
    info.update(
        reference=ref.report(),
        variables=len(point.z),
        responses=len(pairs),
        protected_features=len(protected),
        nominated=len(focus),
        focal_cells=len(groups),
        max_origin_gap=float(np.max(abs(point.cells[:, :, 0, 0] - origin))),
    )
    if not len(point.z):
        return finish("no_variables")
    if ref.hits == len(focus) or ref.loss <= 1e-14:
        return finish("no_direction_required")
    caps = _ceilings(ref, room, prior)
    if np.any(caps <= 0):
        return finish("unresolved_zero_ceiling")

    def check(trial):
        if trial is None:
            return False
        t = trial.trial
        if not (
            protected <= trial.passed
            and t.point.misses <= point.misses
            and t.point.retained >= point.retained
            and np.all(base._matrices(t)[:, 0, 0] <= caps)
        ):
            rejected["protection"] += 1
            return False
        if trial.hits <= ref.hits and (
            trial.loss >= ref.loss or t.point.cost >= point.cost
        ):
            rejected["no_gain"] += 1
            return False
        return True

    def retain(trial):
        """Keep genuinely distinct evaluated points, including smaller moves."""
        z = trial.trial.point.z
        for i, other in enumerate(kept):
            if np.max(abs(z - other.trial.point.z)) <= 1e-3 * np.max(abs(z)):
                kept[i] = min(trial, other, key=_Fit.rank)
                break
        else:
            kept.append(trial)
        kept.sort(key=_Fit.rank)
        del kept[3:]

    current = ref
    radius = 1.0
    reason = "budget"
    while calls < limit:
        budget = limit - 2 if accepted and limit >= 6 else limit
        if calls >= budget:
            break
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                step = base._step(current.trial, caps, radius)
        except (ArithmeticError, np.linalg.LinAlgError):
            reason = "unresolved_quadratic"
            break
        if not np.isfinite(step).all():
            reason = "unresolved_quadratic"
            break
        p = current.trial.point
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
            v = run(z)
            if check(v) and v.rank() < current.rank():
                retain(v)
                current = v
                accepted += 1
                radius = (
                    min(1.0, radius * 1.5)
                    if p.cost - v.trial.point.cost > 0.7 * expected
                    else radius / 2
                )
                break
            step *= 0.5
        if current.trial.point is p:
            if calls < budget:
                reason = "no_verified_step"
            break
        if current.loss <= 1e-12:
            reason = "small_residual"
            break

    if kept:
        for fraction in (0.5, 0.125):
            if calls >= limit:
                break
            z = current.trial.point.z * fraction
            if not np.any(z) or any(np.array_equal(z, k.trial.point.z) for k in kept):
                continue
            v = run(z)
            if check(v):
                retain(v)
    return finish(reason)
