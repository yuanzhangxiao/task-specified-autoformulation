"""Explicit process hypotheses driven by abstract ports of a formal task.

These implement mathematical interpretations, not an identification of the
underlying physical entity from reachability alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from itertools import permutations, product

import numpy as np

from autoformalism.research import formal_task as ft

from .generation import Settings
from .grammar import assigned, bindings
from .numerics import RATES, Fold, Prediction, linear


def integrate(
    t: np.ndarray,
    forces: np.ndarray,
    initial: np.ndarray,
    field: Callable,
    *,
    steps: int = 1,
    max_step: float = 0.01,
) -> np.ndarray:
    """Batched RK4 with substeps for linearly interpolated drives."""
    if steps < 1 or max_step <= 0 or forces.shape[1:] != (len(t), len(initial)):
        raise ValueError("Invalid ODE design")
    z = initial.copy()
    hist = [z]
    for i, dt in enumerate(np.diff(t)):
        count = steps * max(1, int(np.ceil(dt / max_step)))
        h = dt / count
        left, right = forces[:, i], forces[:, i + 1]
        dz = (right - left) / count
        for j in range(count):
            start = left + j * dz
            mid = start + 0.5 * dz
            k1 = field(z, start)
            k2 = field(z + h * 0.5 * k1, mid)
            k3 = field(z + h * 0.5 * k2, mid)
            k4 = field(z + h * k3, start + dz)
            z = z + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        hist.append(z)
    out = np.stack(hist, axis=1)
    if not np.isfinite(out).all():
        raise ArithmeticError("Failed internal-state propagation")
    return out


@dataclass
class Feedback:
    """A signed saturating return, a linear return and feedforward alternatives."""

    f: Fold
    m: ft.Feedback
    refine: int = 1
    cache: dict = field(default_factory=dict)

    def _states(self, mode: str, a: float, gain: float) -> np.ndarray:
        key = mode, a, gain
        if key in self.cache:
            return self.cache[key]
        x = self.f.x(self.m.source) / self.f.scale(self.m.source)

        def rhs(z, u):
            first, second = z.T
            returned = np.tanh(second) if mode == "nonlinear" else second
            forward = np.tanh(first) if mode == "forward" else first
            return a * np.column_stack(
                (u[0] - first + gain * returned, forward - second)
            )

        values = integrate(
            self.f.time,
            x.T[None],
            np.zeros((len(x), 2)),
            rhs,
            steps=self.refine,
            max_step=0.25 / a,
        )
        self.cache[key] = values
        return values

    def candidates(self, p: Settings) -> Iterator[Prediction]:
        x, y = self.m.source, self.m.target
        f = self.f
        mode = p["loop"]
        signs = (-0.5, 0.5) if mode in ("linear", "nonlinear") else (0.0,)
        for a, gain in product(RATES, signs):
            base = {y: np.broadcast_to(f.starts[y], f.shape)}
            effects = {"drift": {y: f.lag("@constant", a)}}
            if mode != "off":
                z = self._states(mode, a, gain)
                for i in range(2):
                    effects[f"state/{i}"] = {y: z[:, :, i]}
            if p["instant"] == "on":
                effects["instant"] = {y: f.signals[x] - f.signals[x][:, :1]}
            yield linear(f, base, effects, (a, gain))


@dataclass
class Balance:
    """Restoring transport plus exchange, with a separate variable source.

    dy/dt=a(T-y)+b(E-y)+source+offset. Removed forcings keep the same
    relaxation, centered on a fitted constant. For a present dynamic port use
    the response to its current driver, a supplied proxy or both.
    """

    f: Fold
    m: ft.Balance
    _ports: tuple[ft.Assignment, ...] = field(init=False)

    def __post_init__(self):
        self._ports = bindings(self.f.task, self.m)

    def candidates(self, p: Settings) -> Iterator[Prediction]:
        f = self.f
        u = self._ports[int(p["binding"])]
        p = assigned(p, u)
        y = self.m.target
        for total, slow in permutations(RATES, 2):

            def signal(name, mode, alpha=total, beta=slow):
                if mode in ("lag", "combined"):
                    return beta * f.twice(name, alpha, beta)
                return f.lag(name, alpha)

            terms = {"offset": {y: f.lag("@constant", total)}}
            s = p["source"]
            if s in ("lag", "combined", "current"):
                terms["production"] = {y: signal(u.source_driver, s)}
            if s in ("proxy", "combined"):
                terms["production_aux"] = {y: f.lag(u.source_auxiliary, total)}
            e = p["exchange"]
            flows = []
            if e in ("lag", "combined", "current"):
                flows.append(signal(u.exchange_driver, e))
            if e in ("proxy", "combined"):
                flows.append(f.lag(u.exchange_auxiliary, total))
            exchange = sum(flows) / len(flows) if flows else 0.0
            transport = f.lag(u.transport, total) if p["transport"] == "on" else 0.0
            direct = (u.transport,) if p["transport"] == "on" else ()
            for name in f.additional(p["binding"], direct, y, total, slow):
                terms[name] = {y: f.lag(name, total)}
            start = f.starts[y] * np.exp(-total * f.time)
            for share in (0.25, 0.5, 0.75):
                base = start + total * (share * transport + (1 - share) * exchange)
                yield linear(f, {y: base}, terms, (total, slow, share))


@dataclass
class Storage:
    """A conservative transfer uses exactly the source outlet in both balances.

    Time is normalized, with volume fluxes converted using the duration.
    Additional effects of fixed quantities modulate the outlet rate.
    """

    f: Fold
    m: ft.Storage
    refine: int = 1
    cache: dict = field(default_factory=dict)

    def candidates(self, p: Settings) -> Iterator[Prediction]:
        f, m = self.f, self.m
        y = m.target

        def survey(x):
            return f.signals[x][:, 0]

        area = survey(m.local.area)
        if np.min(area) <= 0:
            raise ValueError("Need positive storage area")
        h0 = f.starts[y][:, 0]
        level = survey(m.local.threshold) if p["outlet"] == "threshold" else 0.0
        local = f.signals[m.local.inflow] if p["inlet"] == "on" else np.zeros(f.shape)
        extras = [k[6:] for k, v in p.items() if k.startswith("extra/") and v == "on"]
        change = 0.0
        inflow = np.zeros(f.shape)
        for x in extras:
            if x in f.task.names("fixed_covariates"):
                change = change + 0.25 * np.tanh(f.x(x)[:, 0] / f.scale(x))
            else:
                inflow = inflow + f.signals[x]
        source = m.upstream
        vol = survey(source.area) if source else 1.0
        if np.min(vol) <= 0:
            raise ValueError("Need positive upper area")
        rate_mult = np.exp(change)
        upstream = np.zeros(f.shape)
        upper_start = np.zeros(len(h0))
        upper_level = 0.0
        if source:
            upper_start = survey(source.initial)
            upper_level = survey(source.threshold) if p["upper"] == "threshold" else 0.0
            if p["second"] == "on":
                upstream = f.signals[source.inflow]
        fraction = {"equal": 1.0, "off": 0.0, "attenuated": 0.5}[
            p.get("transfer", "off")
        ]
        initial = np.column_stack((h0, upper_start))
        active = tuple(x for x in extras if x in f.task.names("external_inputs"))
        extras_gain = (0.01, 0.1, 1.0) if active else (0.0,)
        # |tanh| <= 1. Use the same safe bound for every rival and every
        # schedule. An omitted survey value must not change the fitting mesh.
        fixed = sum("extra/" + x in p for x in f.task.names("fixed_covariates"))
        bound = float(np.exp(0.25 * fixed))
        for a, b, extra in product(RATES, RATES if source else (0.0,), extras_gain):
            key = (
                a,
                b if fraction else 0.0,
                p["inlet"],
                p["outlet"],
                p.get("upper") if fraction else None,
                p.get("second") if fraction else None,
                fraction,
                active,
                extra,
                np.asarray(rate_mult).tobytes(),
            )
            if key not in self.cache:
                drain = a * rate_mult if p["outlet"] != "blocked" else 0.0

                def field_(state, forcing, drain=drain, b=b):
                    lo, hi = state.T
                    loss = drain * np.maximum(lo - level, 0.0)
                    transfer = b * vol * np.maximum(hi - upper_level, 0.0)
                    return np.column_stack(
                        (
                            (forcing[0] + fraction * transfer) / area - loss,
                            (forcing[1] - transfer) / vol,
                        )
                    )

                forcing = f.duration * np.stack(
                    ((local + extra * inflow).T, upstream.T)
                )
                path = integrate(
                    f.time,
                    forcing,
                    initial,
                    field_,
                    steps=self.refine,
                    max_step=0.3 / max(a * bound, b),
                )
                self.cache[key] = path[:, :, 0]
            yield Prediction({y: self.cache[key]}, {}, 0, (a, b, extra))
