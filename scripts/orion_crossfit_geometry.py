"""Training-only response losses and safeguards for local rollout steps."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from autoformalism.research import fit_protection
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.staged_fit_search import Search


@dataclass(frozen=True)
class Pair:
    """A within-grid response, oriented by the existing schedule matcher."""

    event: dict
    target: int
    on: slice
    off: slice
    peak: int
    observed: np.ndarray
    weight: float
    strongest: bool
    companion: bool
    time: np.ndarray

    def delta(self, values: np.ndarray) -> np.ndarray:
        return values[self.target, self.on] - values[self.target, self.off]


def _pairs(e: Search, ref: dict, spans: dict) -> list[Pair]:
    # fit_contrasts.assess calls schedule_pairs and input_contrast_revision.
    # Changed auxiliaries still receive the original safeguards, but have no
    # weight in the intervention objective.
    records = ref["contrasts"]["pairs"]
    sizes = Counter()
    best = {}
    reversals = set()
    times = {r.trajectory_id: np.asarray(r.time) for r in e.rows}
    for i, p in enumerate(records):
        if p["changed_auxiliaries"]:
            continue
        key = p["driver"], p["target"]
        sizes[key] += 1
        if p["informative"] and not p["sign_ok"]:
            reversals.add((p["driver"], p["on"], p["off"]))
        if key not in best or abs(records[best[key]]["observed"]) < abs(p["observed"]):
            best[key] = i
    result = []
    for i, p in enumerate(records):
        key = p["driver"], p["target"]
        j = e.names.index(p["target"])
        a, b = (spans[p[k]] for k in ("on", "off"))
        on = slice(a.start + p["start"], a.stop)
        off = slice(b.start + p["start"], b.stop)
        truth = e.obs[j, on] - e.obs[j, off]
        peak = int(np.argmax(abs(truth)))
        if float(truth[peak]) != p["observed"]:
            raise ValueError("Training response does not match reference")
        weight = 0.0 if p["changed_auxiliaries"] else 1.0 / (len(sizes) * sizes[key])
        companion = p["adequate"] and (p["driver"], p["on"], p["off"]) in reversals
        result.append(
            Pair(
                p,
                j,
                on,
                off,
                peak,
                truth,
                weight,
                best.get(key) == i,
                companion,
                times[p["on"]][p["start"] :],
            )
        )
    return result


def _gram(a: np.ndarray) -> np.ndarray:
    return (a.T @ a) / len(a)


def _wave(pair: Pair, delta: np.ndarray, scale: float, slot: int) -> np.ndarray:
    """Balance physical units and responses without dividing by a quiet pair."""
    p = pair.event
    rms = p["rms"] if p["informative"] else scale
    error = delta.copy()
    error[:, 0] -= pair.observed
    loss = _gram(error / rms)
    if p["informative"]:
        at = error[pair.peak] / abs(p["observed"])
        # Equalize the two adequacy tolerances in the response-focused slots.
        weight = (POLICY["max_relative_rmse"] / POLICY["max_relative_peak_error"]) ** 2
        loss += (weight if slot in (1, 2) else 0.25) * np.outer(at, at)
    if slot == 2 and len(error) > 1:
        # First differences emphasize the rise and decay, not just height.
        unit = max(np.sqrt(np.mean(np.diff(pair.observed) ** 2)), rms / len(error))
        slopes = np.diff(error, axis=0) / unit
        loss += 0.25 * _gram(slopes)
        if pair.strongest and 0 < pair.peak < len(error) - 1:
            local = slopes[pair.peak - 1 : pair.peak + 1].mean(axis=0)
            loss += np.outer(local, local)
    return loss


def _linear(row: np.ndarray) -> np.ndarray:
    """Represent an affine inequality r0 + r'd <= 0 as a homogeneous matrix."""
    q = np.zeros((len(row), len(row)))
    q[0, :] = row * 0.5
    q[:, 0] += row * 0.5
    return q


def _cap(gram: np.ndarray, cap: float) -> np.ndarray:
    q = gram / max(cap, 1e-16)
    q[0, 0] -= 1.0
    return q


def _response_caps(pair: Pair, delta: np.ndarray) -> list[np.ndarray]:
    """Keep correct signs, adequate contrasts and strong well-fitted extrema."""
    p = pair.event
    if not p["sign_ok"]:
        return []
    ratio = delta[pair.peak] / p["observed"]
    if not p["adequate"]:
        return [_linear(-ratio)]
    amplitude = POLICY["max_relative_peak_error"]
    wave = POLICY["max_relative_rmse"]
    if pair.strongest or pair.companion:
        margin = 1e-8 if pair.companion else 0.01
        wave = min(wave, p["rmse"] / p["rms"] + margin)
        amplitude = min(amplitude, abs(p["predicted"] / p["observed"] - 1.0) + margin)
    # Reserve up to one basis point for finer replay without excluding a
    # baseline already at the physical guard.
    wave -= min(1e-4, max(0.0, wave - p["rmse"] / p["rms"]) * 0.1)
    amplitude -= min(
        1e-4, max(0.0, amplitude - abs(p["predicted"] / p["observed"] - 1.0)) * 0.1
    )
    error = delta.copy()
    error[:, 0] -= pair.observed
    unit = np.zeros_like(ratio)
    unit[0] = 1.0
    return [
        _cap(_gram(error / p["rms"]), wave**2),
        _linear(ratio - (1.0 + amplitude) * unit),
        _linear((1.0 - amplitude) * unit - ratio),
    ]


def _extrema(pair: Pair, delta: np.ndarray) -> tuple[np.ndarray, float]:
    k = int(np.argmax(abs(delta)))
    distance = abs(pair.time - pair.time[pair.peak])
    ok = distance <= distance[k]
    if not pair.companion:
        ok[1:] |= ok[:-1].copy()
        ok[:-1] |= ok[1:].copy()
    margin = 1e-8 if pair.companion else 0.01
    return ok, abs(delta[k] / pair.event["observed"] - 1.0) + margin


class Geometry:
    """Compress all sample losses into quadratic forms for a linearized rollout."""

    def __init__(self, e: Search, ref: dict, anchor: np.ndarray, slot: int):
        self.e = e
        self.slot = slot
        ends = np.cumsum([0] + [len(r.time) for r in e.rows])
        self.spans = {
            r.trajectory_id: slice(ends[i], ends[i + 1]) for i, r in enumerate(e.rows)
        }
        self.pairs = _pairs(e, ref, self.spans)
        self.focus = [
            p
            for p in self.pairs
            if p.companion or (p.strongest and p.event["adequate"])
        ]
        self.extremes = [_extrema(p, p.delta(anchor)) for p in self.focus]
        self.limits = fit_protection.limits(ref)
        self.scale = max(ref["nmse"], 1e-6)
        self.focus_output = max(
            (p for p in self.pairs if p.weight and p.event["informative"]),
            key=lambda p: p.event["rmse"] / p.event["rms"],
            default=None,
        )

    def peak_ok(self, y: np.ndarray) -> bool:
        """Never worsen the timing or magnitude of a good companion response."""
        for p, (ok, amplitude) in zip(self.focus, self.extremes, strict=True):
            curve = p.delta(y) / p.event["observed"]
            k = int(np.argmax(abs(curve)))
            if not ok[k] or abs(curve[k] - 1.0) > amplitude:
                return False
        return True

    def _local_guards(self, data: np.ndarray) -> list[np.ndarray]:
        """Constrain active extrema of the local model. Recheck all true samples."""
        caps = []
        for row in self.e.rows:
            s = self.spans[row.trajectory_id]
            for j, name in enumerate(self.e.names):
                values = data[j, s]
                floors = []
                if self.e.contract["target_domains"][name] != "unspecified":
                    floors.append(0.0)
                offsets = self.e.spec["evidence"].get("offsets", {})
                if name in offsets:
                    floors.append(row.auxiliaries[offsets[name]])
                for floor in floors:
                    gap = values[:, 0] - floor
                    k = int(np.argmin(gap))
                    bound = values[k].copy()
                    bound[0] = gap[k] - min(
                        max(gap[k], 0.0) * 0.1, self.e.scale[j] * 1e-5
                    )
                    caps.append(_linear(-bound / self.e.scale[j]))
        for p, (ok, amp) in zip(self.focus, self.extremes, strict=True):
            curve = p.delta(data) / p.event["observed"]
            high = curve[np.argmax(np.where(ok, curve[:, 0], -np.inf))]
            for sign in (1.0, -1.0):
                row = sign * high
                row[0] -= sign + amp
                caps.append(_linear(row))
                if not ok.all():
                    other = np.argmax(np.where(ok, -np.inf, sign * curve[:, 0]))
                    caps.append(_linear(sign * curve[other] - high))
        return caps

    def system(self, y: np.ndarray, jac: np.ndarray | None = None):
        """Column zero denotes the rollout, subsequent columns its tangent."""
        data = (
            y[..., None] if jac is None else np.concatenate((y[..., None], jac), axis=2)
        )
        e = self.e
        error = data.copy()
        error[:, :, 0] -= e.obs
        error /= e.scale[:, None, None]
        slack = fit_protection.ROUND_OFF * 0.5
        caps = self._local_guards(data) if jac is not None else []
        by_event = []
        for name, s in self.spans.items():
            block = np.array([_gram(a[s.start + 1 : s.stop]) for a in error])
            by_event.append(block)
            for j, target in enumerate(e.names):
                caps.append(_cap(block[j], self.limits["events"][name][target] + slack))
            caps.append(
                _cap(block.mean(axis=0), self.limits["total_by_event"][name] + slack)
            )
        means = np.mean(by_event, axis=0)
        pooled = means.mean(axis=0)
        caps.append(_cap(pooled, self.limits["nmse"] + slack))
        for j, k in enumerate(e.names):
            caps.append(_cap(means[j], self.limits["per_target"][k] + slack))
        loss = pooled * ((0.01, 0.01, 0.01, 0.25)[self.slot] / self.scale)
        for p in self.pairs:
            delta = p.delta(data)
            if p.weight:
                loss += p.weight * _wave(p, delta, e.scale[p.target], self.slot)
            caps.extend(_response_caps(p, delta))
        q = np.stack(caps)
        if not np.isfinite(q).all() or not np.isfinite(loss).all():
            raise ArithmeticError("Non-finite local response problem")
        return loss, q
