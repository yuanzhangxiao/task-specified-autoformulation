"""Paired fixed-equation refits of a pre-existing single-exposure route."""

from __future__ import annotations

import numpy as np

from autoformalism.research import common_input_revision as common
from autoformalism.research import discovery_checks as checks
from autoformalism.research import input_contrast_revision as edits
from autoformalism.research.feature_refit import FeatureSearch, _square
from autoformalism.research.revision_search import PAIR_WEIGHT, PEAK_SHARE
from autoformalism.research.staged_fit_search import Search

SEED = 314
LIMIT = 520
ARMS = ("ordinary", "protected")
STARTS = ("supplied", "perturbed")
TOTAL = 1.05
PER_TARGET = 1.1


def audit_pairs(training: list, curves: list, scales: dict) -> dict:
    """Audit every matched schedule contrast, including both-active pairs."""
    return {
        key: edits.contrasts(common.schedule_pairs(training, key), curves, scales)
        for key in sorted(training[0]["inputs"])
    }


def focus(inputs: dict, reports: dict, scales: dict) -> dict:
    """Match the original admission gate without using the predicted sign."""
    choices = []
    for driver, status in inputs.items():
        targets = reports[driver]
        if status["status"] != "single_event" or not targets:
            continue
        target = min(targets, key=lambda k: (-targets[k]["signal_sd"], k))
        if (
            all(
                p["rms"] > edits.POLICY["signal_floor_sd"] * scales[target]
                for p in targets[target]["pairs"]
            )
            and targets[target]["signal_sd"] > edits.POLICY["signal_floor_sd"]
        ):
            choices.append((driver, target))
    if len(choices) != 1:
        raise ValueError("Expected a unique informative single-exposure input")
    driver, target = choices[0]
    return {
        "driver": driver,
        "target": target,
        "pairs": reports[driver][target]["pairs"],
    }


def windows(engine, request: dict) -> list:
    """Derive the post-onset samples and maximum observed contrast from training."""
    offsets = {}
    cursor = 0
    for r in engine.rows:
        offsets[r.trajectory_id] = (cursor, len(r.time), r.time)
        cursor += len(r.time)
    channel = engine.names.index(request["target"])
    result = []
    for p in request["pairs"]:
        slices = []
        for key in (p["on"], p["off"]):
            start, length, time = offsets[key]
            slices.append(slice(start + p["start"], start + length))
        on, off = slices
        signal = (engine.obs[channel, on] - engine.obs[channel, off]) / engine.scale[
            channel
        ]
        peak = int(np.argmax(abs(signal)))
        rms = float(np.mean(signal**2) ** 0.5)
        if (
            rms <= edits.POLICY["signal_floor_sd"]
            or p["peak_time"] != time[p["start"] + peak]
        ):
            raise ValueError("Unresolved or inconsistent contrast")
        result.append((channel, on, off, peak, rms, abs(signal[peak])))
    return result


class FixedSearch(FeatureSearch):
    """Minimize ordinary trajectory MSE with an optional rare-response loss."""

    def __init__(self, e, before, request):
        self.pairs = windows(e, request)
        self.protect = False
        self.best = None
        events = {
            r["trajectory_id"]: checks.error([r], e.scales)[0] for r in before["curves"]
        }
        super().__init__(
            e,
            e.formula["parameters"],
            events,
            self.residual,
            np.full_like(e.start, -np.inf),
            np.full_like(e.start, np.inf),
        )
        self.limits = (
            np.array([before["per_target"][n] for n in e.names]) * (PER_TARGET - 0.001)
            + 1e-12
        )
        self.overall = before["nmse"] * (TOTAL - 0.001) + 1e-12
        # Preserve the stricter independent replay guard at both resolutions.
        for floor in self.floors:
            for j, name in enumerate(e.names):
                if e.contract["target_domains"][name] == "nonnegative":
                    floor[j, floor[j] == 0] = -1e-11

    def residual(self, error):
        """Equal event and output mass, plus the pre-existing paired objective."""
        parts = []
        n = len(self.e.names) * len(self.e.rows)
        for s in self.slices:
            block = error[:, s][:, 1:, :]
            parts.append(
                block.reshape(-1, error.shape[-1]) / np.sqrt(n * block.shape[1])
            )
        if self.protect:
            share = PAIR_WEIGHT / len(self.pairs)
            for channel, on, off, peak, rms, amp in self.pairs:
                difference = error[channel, on] - error[channel, off]
                parts.append(
                    difference
                    * (np.sqrt(share * (1 - PEAK_SHARE) / len(difference)) / rms)
                )
                parts.append(
                    difference[peak : peak + 1] * (np.sqrt(share * PEAK_SHARE) / amp)
                )
        joined = np.concatenate(parts)
        return joined * np.sqrt(len(joined))

    def evaluate(self, z, derivatives=False):
        if self.calls >= LIMIT:
            raise TimeoutError
        errors, features, matrix = super().evaluate(z, derivatives)
        scores = np.stack(
            [
                np.mean([_square(row[s][1:]) for s in self.slices], axis=0)
                for row in errors
            ]
        )
        guards = -np.vstack(
            (scores / self.limits[:, None], scores.mean(axis=0) / self.overall)
        )
        guards[:, 0] += 1
        values = np.vstack((matrix, guards))
        if values[1:, 0].min() >= -1e-8 and (
            self.best is None or values[0, 0] < self.best[0]
        ):
            p = dict(zip(self.e.keys, self.decode(z).tolist(), strict=True))
            self.best = float(values[0, 0]), p
        return errors, features, values

    def run(self, start: dict, arm: str) -> dict:
        """Bound residual plus derivative evaluations separately for each fit."""
        if arm not in ARMS:
            raise ValueError("Unknown objective")
        self.protect = arm == "protected"
        self.calls = self.jacobians = 0
        self.best = None
        try:
            shot = self.solve(start, limit=LIMIT)
        except TimeoutError:
            score, params = self.best or (None, None)
            shot = {
                "stop": "budget",
                "success": False,
                "terminal": None,
                "parameters": params,
                "feature_mse": score,
                "calls": self.calls,
                "jacobians": self.jacobians,
            }
        return shot | {"budget": LIMIT}


def prepare(contract, spec, train):
    support = common.inventory(spec, train)
    engine = Search(contract, spec, train, support, SEED)
    checked = engine.replay({"parameters": spec["formula"]["parameters"]})
    if checked is None:
        raise ValueError("Original graph failed replay")
    before = checked[1]
    request = focus(
        support["inputs"],
        audit_pairs(train, before["curves"], engine.scales),
        engine.scales,
    )
    starts = {
        label: dict(zip(engine.keys, x.tolist(), strict=True))
        for label, x in zip(STARTS, engine.starts, strict=True)
    }
    return FixedSearch(engine, before, request), starts, request
