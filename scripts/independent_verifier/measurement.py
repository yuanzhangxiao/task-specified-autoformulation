"""Simultaneous checks of observed returns under a declared measurement model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from scripts.controlled_recovery import design

from . import training


def noise(law: dict, target: str) -> float:
    """Read the supplied error SD in observed units, with no rescaling."""
    required = {"starts", "time", "external_inputs", "auxiliaries", "fixed_covariates"}
    mode = law.get("post_start_errors")
    sigma = law.get("target_sd", {}).get(target)
    if (
        law.get("protocol") != "measured-targets-v1"
        or law.get("clipping") is not False
        or not required.issubset(law.get("exact", ()))
        or mode not in {"none", "independent_centered_gaussian"}
        or type(sigma) not in (int, float)
        or not math.isfinite(sigma)
        or sigma < 0
        or (mode == "none" and sigma != 0)
    ):
        raise ValueError("Undeclared or unsupported error law")
    return float(sigma)


def critical(total: int) -> float:
    """Absolute Gaussian cutoff for 95% simultaneous coverage by a union bound."""
    if type(total) is not int or total < 0:
        raise ValueError("Invalid number of comparisons")
    return -NormalDist().inv_cdf(0.025 / total) if total else 0.0


@dataclass(frozen=True)
class Pair:
    """Clock indices of actual samples shared by a step and its matched control."""

    on: int
    off: int
    start: int
    end: int
    prefix: tuple[int, ...]
    held: tuple[int, ...]

    @property
    def count(self) -> int:
        """The common measured start is exact, all other samples may be noisy."""
        return len(self.prefix) - 1 + 2 * len(self.held)

    @classmethod
    def restrict(cls, step: design.Step, off: int, mask: np.ndarray) -> Pair:
        if (
            mask.dtype != bool
            or mask.ndim != 1
            or not 0 <= step.start < step.plateau <= step.end < len(mask)
            or not mask[0]
            or step.on == off
        ):
            raise ValueError("Unusable step or mask")
        samples = np.flatnonzero(mask)
        pre = samples[samples <= step.start]
        idx = samples[(samples >= step.plateau) & (samples <= step.end)]
        return cls(
            step.on, off, step.start, step.end, tuple(pre.tolist()), tuple(idx.tolist())
        )


def matched(t: training.Training, source: str) -> tuple[list[Pair], list[dict]]:
    """Match on exact preparation, schedules and starts before reading responses."""
    b = t.brief
    if source not in b.u:
        return [], [{"reason": "not_external_input"}]
    if b.task.initialization != "common_hidden_preparation":
        return [], [{"reason": "shared_preparation_not_declared"}]
    name = b.keys[source]
    if name in b.task.names("fixed_covariates"):
        return [], [{"reason": "constant_role"}]
    masks = np.split(t.measured, t.data.mesh.batch.sizes.cumsum()[:-1])
    events = [design.event(b, r) for r in t.rows]
    pairs: list[Pair] = []
    issues = []
    for i, a in enumerate(events):
        step, why = design.first_move(i, a, name)
        if step is None:
            issues.append({"on": i, "reason": why})
            continue
        controls = [
            j
            for j, e in enumerate(events)
            if j != i and design.matches(a, e, name, step.end)
        ]
        if not controls:
            issues.append({"on": i, "reason": "no_control"})
        for j in controls:
            n = step.end
            mask = np.r_[True, masks[i][:n] & masks[j][:n]]
            pairs.append(Pair.restrict(step, j, mask))
    return pairs, issues


def direction(values: np.ndarray, radius: float) -> int:
    """Certify a dominant sign and a return toward zero on the observed plateau."""
    if not math.isfinite(radius) or radius < 0 or not np.isfinite(values).all():
        raise ValueError("Invalid error envelope")
    if len(values) < 2:
        return 0
    last = abs(float(values[-1])) + radius
    for sign in (1, -1):
        z = sign * values
        if float(z.max()) - radius > max(last, -float(z.min()) + radius):
            return sign
    return 0


def check(pair: Pair, y: np.ndarray, sigma: float, q: float) -> dict:
    """Check one pair with simultaneous uncertainty or exact simulated levels.

    Only the explicitly observed indices are read. The exact starting observations
    cannot disagree, even in a setting with positive measurement error.
    """
    if not (math.isfinite(sigma) and math.isfinite(q) and sigma >= 0 and q >= 0):
        raise ValueError("Invalid measurement error")
    if sigma and q == 0:
        raise ValueError("Missing calibration for noisy contrasts")
    base = pair.prefix[-1]
    a, b = y[pair.on], y[pair.off]
    if a[0] != b[0]:
        raise ValueError("Different exact initial observations")
    pre = list(pair.prefix)
    idx = list(pair.held)
    levels = np.array([a[pre + idx], b[pre + idx]])
    if not np.isfinite(levels).all():
        raise ValueError("Missing measured levels")
    rounding = 64 * math.ulp(float(np.abs(levels).max()))
    pre_width = math.sqrt(2) * sigma * q + rounding
    gap = float(np.abs(a[pre] - b[pre]).max())
    compatible = gap <= pre_width
    absolute = a[idx] - a[base]
    controlled = absolute - (b[idx] - b[base])
    width = math.sqrt(1 + int(base > 0)) * sigma * q
    v = direction(absolute, width + rounding)
    w = direction(controlled, math.sqrt(2) * width + rounding)
    sign = v if compatible and v == w else 0
    return {
        "compatible": compatible,
        "prefix_gap": gap,
        "prefix_radius": pre_width,
        "absolute": v,
        "controlled": w,
        "established": sign,
    }
