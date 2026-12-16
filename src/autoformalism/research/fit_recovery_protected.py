"""Challenge an informative, missed response under the original preservation caps."""

from __future__ import annotations

from copy import copy

import numpy as np

from autoformalism.research.feature_refit import _square
from autoformalism.research.fit_protection import ProtectedSearch
from autoformalism.research.fit_recovery_search import _tangent
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.staged_fit_search import Search


def excess(mse: np.ndarray, threshold: float) -> np.ndarray:
    """Squared positive RMS excess with an optional row of derivatives."""
    if mse[0] <= threshold**2:
        return np.zeros_like(mse)
    rms = np.sqrt(mse[0])
    return np.r_[(rms - threshold) ** 2, (1 - threshold / rms) * mse[1:]]


class Challenge(ProtectedSearch):
    """Prioritize both contrast gates, including the tail, over a single point."""

    interior = False

    def __init__(self, e: Search, reference: dict, rare: list[str], budget: int):
        super().__init__(e, reference, rare, budget)
        self.holds = []
        offsets = {
            r.trajectory_id: s.start for r, s in zip(e.rows, self.slices, strict=True)
        }
        for item in reference["landmarks"]:
            if not item.get("reversal_retained"):
                continue
            # Keep both signs at the observed samples. Redetect the two peaks
            # independently on replay, as these local guards are insufficient.
            j = e.names.index(item["target"])
            origin = offsets[item["trajectory_id"]]
            i, t, k = item["observed_pair"]["indices"]
            self.holds.extend(
                [(j, origin + i, origin + t), (j, origin + k, origin + t)]
            )
        self.allow = []
        for pair in reference["contrasts"]["pairs"]:
            if pair["informative"] and pair["mandatory"] and not pair["adequate"]:
                self.allow.append(bounds(pair))

    def extra(self, errors):
        for j, high, low in self.holds:
            diff = errors[j, high] - errors[j, low]
            diff[0] += (self.e.obs[j, high] - self.e.obs[j, low]) / self.e.scale[
                j
            ] - 1e-6
            yield diff
        for (ch, on, off, peak, rms, amp), (wave, level) in zip(
            self.pairs, self.allow, strict=True
        ):
            diff = errors[ch, on] - errors[ch, off]
            for v, limit in ((diff, rms * wave), (diff[peak : peak + 1], amp * level)):
                slack = -_square(v) / limit**2
                slack[0] += 1
                yield slack

    def run(self, start: dict) -> dict:
        shot = super().run(start)
        if (
            self.interior
            and self.best
            and (
                shot["feature_mse"] is None or self.best[0] + 1e-9 < shot["feature_mse"]
            )
        ):
            shot.update(
                feature_mse=self.best[0],
                parameters=self.best[1],
                terminal_matches=False,
            )
        return shot

    def loss(self, errors: np.ndarray, ordinary: np.ndarray) -> np.ndarray:
        if not self.pairs:
            return ordinary
        result = ordinary * 0.001
        for channel, on, off, peak, rms, amp in self.pairs:
            diff = errors[channel, on] - errors[channel, off]
            for v, scale, metric in (
                (diff, rms, "max_relative_rmse"),
                (diff[peak : peak + 1], amp, "max_relative_peak_error"),
            ):
                result += excess(_square(v) / scale**2, POLICY[metric] - 0.005) / len(
                    self.pairs
                )
        return result

    def evaluate(self, z, derivatives=False):
        best = self.best
        errors, features, matrix = super().evaluate(z, derivatives)
        self.best = best
        matrix[0] = self.loss(errors, matrix[0])
        n_base = len(matrix)
        matrix = np.vstack((matrix, *self.extra(errors)))
        if not np.isfinite(matrix).all():
            raise ArithmeticError("Invalid response objective")
        if matrix[1:, 0].min() >= -1e-8 and (best is None or matrix[0, 0] < best[0]):
            params = dict(zip(self.e.keys, self.decode(z).tolist(), strict=True))
            self.best = float(matrix[0, 0]), params
        if self.interior:
            # Evaluate checkpoints under the ordinary guards first. Ask SQP for
            # a slightly interior path so iterates can survive fine replay.
            n = len(self.caps) + len(self.signs)
            offset = 1 + len(self.budgets) + sum(map(len, self.floors))
            matrix[offset : offset + 2 * len(self.contrasts), 0] -= 0.002
            matrix[n_base - n : n_base - len(self.signs), 0] -= 0.002
            matrix[n_base + len(self.holds) :, 0] -= 0.002
        return errors, features, matrix


def measures(pair: dict) -> tuple[float, float]:
    return pair["rmse"] / pair["rms"], abs(pair["predicted"] / pair["observed"] - 1)


def bounds(pair: dict) -> tuple[float, float]:
    """Do not worsen a missed component to buy progress on the other."""
    wave, level = measures(pair)
    return max(wave, POLICY["max_relative_rmse"]), max(
        level, POLICY["max_relative_peak_error"]
    )


def rare_block(e: Search, anchor: dict, rare: list[str]) -> Search | None:
    """Identify responsive columns silent on every ordinary event at this point."""

    mask = np.array([r.trajectory_id in rare for r in e.rows for _ in r.time])
    if not mask.any() or mask.all():
        return None
    x = e.vector(anchor["fit"]["parameters"])
    tangent = _tangent(e)(x)
    if not np.isfinite(tangent).all():
        return None
    active = (tangent[:, mask, :] != 0).any(axis=(0, 1)) & (
        tangent[:, ~mask, :] == 0
    ).all(axis=(0, 1))
    if not active.any():
        return None
    block = copy(e)
    block.start = x
    block.free = e.free.copy()
    block.free[e.free] = active
    return block


def guarded(e, anchor: dict, rare: list[str], budget: int) -> Challenge:
    """Express caps relative to the identical baseline on the solver grid."""

    x = e.vector(anchor["fit"]["parameters"])
    values = e.model.run(e.records, x)
    events = {}
    for r, (y, _) in zip(e.rows, values, strict=True):
        events[r.trajectory_id] = {
            k: float(
                np.mean(((y[j, 1:] - np.array(r.targets[k])[1:]) / e.scale[j]) ** 2)
            )
            for j, k in enumerate(e.names)
        }
    per_target = {k: float(np.mean([s[k] for s in events.values()])) for k in e.names}
    aligned = anchor | {
        "events": events,
        "per_target": per_target,
        "nmse": float(np.mean(list(per_target.values()))),
    }
    search = Challenge(e, aligned, rare, budget)
    base = np.array(
        [
            *[events[r.trajectory_id][k] for k in e.names for r in e.rows],
            *[per_target[k] for k in e.names],
            aligned["nmse"],
        ]
    )
    # Reserve a small fraction of the permitted increase for grid drift.
    search.caps -= 0.002 * np.maximum(0, search.caps - base)
    return search
