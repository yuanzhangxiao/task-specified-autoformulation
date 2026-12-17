"""Constrained searches for opposing errors in a measured response pair."""

from __future__ import annotations

import ast
import math
from collections import Counter
from copy import copy

import numpy as np

from autoformalism.research import indirect_search, transfer_revision
from autoformalism.research.construction_parameter_audit import (
    _affine,
    _names,
    _NonAffine,
)
from autoformalism.research.decay_structure import _signs
from autoformalism.research.feature_refit import _square
from autoformalism.research.input_contrast_revision import POLICY
from autoformalism.research.structural_span import Family

BUDGET = 240
PEAK = POLICY["max_relative_peak_error"]
WAVE = POLICY["max_relative_rmse"]
FACTOR = 0.99
FLOOR = 1e-6


def _log_rate(coeff: ast.expr) -> str | None:
    """Only a constant times exp(k) has the promised rate ratio exp(delta)."""
    match coeff:
        case ast.Call(func=ast.Name(id="exp"), args=[ast.Name(id=key)]):
            return key
        case ast.UnaryOp(operand=x):
            return _log_rate(x)
        case ast.BinOp(left=x, op=ast.Mult() | ast.Div(), right=y) if not _names(y):
            return _log_rate(x)
        case ast.BinOp(left=x, op=ast.Mult(), right=y) if not _names(x):
            return _log_rate(y)
    return None


def log_rates(spec: dict, path: dict, free: set[str]) -> list[str]:
    """Find isolated log rates appearing once in a negative self coefficient."""
    graph = spec["graph"]
    receiver = path["downstream"]
    f = Family(spec, [receiver])
    occurrences = Counter(
        n.id
        for rhs in (*f.equations.values(), *f.initial.values())
        for n in ast.walk(rhs)
        if isinstance(n, ast.Name)
    )
    # Only trace dynamical ancestors of the receiving output. Do not
    # release shared clocks, initialization parameters or unrelated rates.
    pending, seen, result = [receiver], set(), set()
    while pending:
        name = pending.pop()
        if name in seen or name not in f.equations:
            continue
        seen.add(name)
        pending.extend(graph["sources"][name])
        if name not in f.rules:
            continue
        try:
            coeff = _affine(f.equations[name], set(f.parameters)).get(name)
        except _NonAffine:
            continue
        if coeff is None or _signs(coeff) != {-1}:
            continue
        key = _log_rate(coeff)
        if key is not None and key in free and occurrences[key] == 1:
            result.add(key)
    return sorted(result)


def targets(mode: str, baseline: list[dict], donor: list[dict]) -> list[tuple]:
    """Set pairwise goals in upstream-first order before either start is run."""
    limits = []
    for i, pair in enumerate(baseline):
        if mode in {"local_joint", "retime_joint", "preserve_nmse"}:
            goal = tuple(max(FLOOR, FACTOR * pair[k]) for k in ("peak", "waveform"))
        elif mode in {"restore_source", "both_references"} and i < len(donor):
            goal = tuple(max(FLOOR, donor[i][k]) for k in ("peak", "waveform"))
        elif mode == "both_references":
            goal = tuple(max(FLOOR, pair[k]) for k in ("peak", "waveform"))
        elif mode in {"fixed_source", "restore_source"}:
            goal = (PEAK, WAVE)
        else:
            raise ValueError("Unknown compensation search")
        limits.append((min(PEAK, goal[0]), min(WAVE, goal[1])))
    return limits


class JointSearch(indirect_search.RouteSearch):
    """Give each measured peak and each complete response equal normalized weight."""

    contrast_reserve = 1e-6

    def __init__(self, engine, active, refs, pairs, limits, areas, origin, nmse_cap):
        local = copy(engine)
        local.formula = engine.formula | {"parameters": origin}
        # A receiver-only refit freezes the verified swapped source at its
        # donor values, which can differ from the original formula seed.
        local.start = local.vector(origin)
        super().__init__(
            local,
            active,
            transfer_revision._search_references(refs),
            pairs,
            budget=BUDGET,
        )
        self.areas = areas
        self.goals = limits
        if nmse_cap is not None:
            # Leave room for solver feasibility tolerances. Replay still
            # requires the original, unrounded NMSE or better.
            self.caps[-1] = min(self.caps[-1], nmse_cap * (1 - self.contrast_reserve))
        # Replace the default constraints for these pairs only. Duplicating
        # them with tighter inequalities makes the active set ill-conditioned.
        self.contrasts = tuple(
            w for w in self.contrasts if w not in [p[:4] for p in self.pairs]
        )

    def bound(self, rates: set[str], signed: set[str], shape: str | None) -> None:
        """Stay on each active gain's sign branch and limit rate changes to 4x."""
        for i, k in enumerate(self.names):
            p = self.origin[self.active[i]]
            if k in rates:
                limits = (-math.log(4), math.log(4))
            elif k == shape:
                limits = (-10 - p, 6 - p)
            elif k in signed and p:
                limits = sorted((-0.9 * p, 3 * p))
            else:
                continue
            self.lo[i], self.hi[i] = np.array(limits) / self.units[i]

    def residual(self, errors):
        blocks = []
        for j, on, off, peak, rms, amplitude in self.pairs:
            diff = errors[j, on] - errors[j, off]
            blocks.extend(
                (
                    diff[peak : peak + 1] / (amplitude * PEAK),
                    diff / (math.sqrt(len(diff)) * rms * WAVE),
                )
            )
        values = np.vstack(blocks)
        return values * math.sqrt(len(values))

    def additional_guards(self, errors):
        guards = []
        for a in self.areas:
            delta = errors[a.channel, a.on] - errors[a.channel, a.off]
            guards.append(a.slacks(delta * self.e.scale[a.channel]))
        for pair, (pmax, wmax) in zip(self.pairs, self.goals, strict=True):
            j, on, off, peak, rms, amplitude = pair
            v = errors[j, on] - errors[j, off]
            for column, cap in (
                (v[peak : peak + 1], pmax * amplitude),
                (v, wmax * rms),
            ):
                row = -_square(column) / cap**2
                row[0] += 1 - self.contrast_reserve
                guards.append(row)
        return tuple(guards)
