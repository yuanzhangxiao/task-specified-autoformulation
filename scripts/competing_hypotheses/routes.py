"""Construct open-loop response laws and filtered regulated fluxes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

from autoformalism.research import formal_task as ft

from .generation import Settings
from .grammar import path_layout
from .lag import parallel
from .numerics import RATES, Fold, Prediction, combine, linear, response


def _start(f: Fold, y: str) -> np.ndarray:
    return np.broadcast_to(f.starts[y], f.shape).copy()


def responses(f: Fold, p: Settings) -> Iterator[Prediction]:
    """Fit upstream outputs first. No reset to measured later targets."""
    order, ports = path_layout(f.task)
    for a in RATES:
        model = Prediction({}, {}, 0, (a,))
        for target in order:
            terms = {target + "/drift": {target: f.lag("@constant", a)}}
            for x, y, _ in ports:
                if y != target:
                    continue
                name = f"{x}/{y}"
                option = p.get(name, "both")
                if option == "off":
                    continue
                known = x in f.signals
                raw = f.signals[x] if known else model.values[x]
                if option in ("direct", "both"):
                    terms[name + "/change"] = {y: raw - raw[:, :1]}
                if option in ("lag", "both"):
                    z = (
                        f.lag(x, a)
                        if known
                        else response(f.time, raw - raw[f.fit].mean(), a)
                    )
                    terms[name + "/lag"] = {y: z}
            part = linear(f, {target: _start(f, target)}, terms, ())
            model = combine(model, part)
        yield model


@dataclass(frozen=True)
class Upstream:
    model: Prediction
    instant: np.ndarray
    integral: np.ndarray
    slow: np.ndarray
    slow_integral: np.ndarray
    bypass: np.ndarray
    bypass_integral: np.ndarray


@dataclass
class Removal:
    """Triangular fits in deviation coordinates with an optional measured loss.

    Fitted R supplies all downstream signals, including on the fitting events.
    The same gain contributes with opposite signs to loss and stock. Integrals
    of rates use the physical duration, since the ODE kernels use normalized time.
    """

    f: Fold
    law: ft.Removal
    _cache: dict[tuple, Upstream] = field(default_factory=dict)

    def upstream(self, p: Settings, a: float, b: float) -> Upstream:
        f, m = self.f, self.law
        parents = (
            "@constant",
            *(x for x in f.task.names("auxiliaries") if x != m.baseline),
            *(
                u
                for u in f.task.names("external_inputs")
                if p["regulator/" + u] == "on"
            ),
        )
        parents += f.additional("", parents, m.source, a, b)
        key = (parents, a, b)
        if key in self._cache:
            return self._cache[key]
        r = m.source
        terms = {"regulator/" + x: {r: f.lag(x, a)} for x in parents}
        fit = linear(f, {r: _start(f, r)}, terms, (a,))
        beta = [fit.coefficients["regulator/" + x] for x in parents]

        def mix(fun):
            return sum(w * fun(x) for x, w in zip(parents, beta, strict=True))

        instant = mix(lambda x: f.lag(x, a))
        integral = mix(lambda x: f.twice(x, 0, a))
        v = mix(lambda x: f.lag(x, b))
        iv = mix(lambda x: f.twice(x, 0, b))
        # Independently blend the per-driver serial filter responses and
        # check them against the alternate state realization.
        slow = mix(lambda x: f.twice(x, a, b))
        iz = mix(lambda x: (f.twice(x, 0, a) - f.twice(x, 0, b)) / (b - a))
        q = parallel(instant, v, slow, a=a, b=b, exclusive_active=False)
        iq = parallel(integral, iv, iz, a=a, b=b, exclusive_active=False)
        entry = Upstream(fit, instant, integral, slow, iz, q, iq)
        self._cache[key] = entry
        return entry

    def model(self, p: Settings, a: float, b: float) -> Prediction:
        f, m = self.f, self.law
        data = self.upstream(p, a, b)
        u, y = m.measured_rate, m.stock
        baseline = f.signals[m.baseline]
        initial = 0 if not u else f.starts[u] - baseline[:, :1]
        dt = f.duration
        b0 = f.centers[m.baseline] + initial
        base = {y: _start(f, y) - dt * (b0 * f.time + f.lag(m.baseline, 0))}
        if u:
            base[u] = baseline + initial
        terms = {"stock/drift": {y: f.time + np.zeros(f.shape)}}
        for s in f.task.names("auxiliaries"):
            if s != m.baseline:
                terms["aux/" + s] = {y: f.lag(s, 0)}
        for s in f.task.names("external_inputs"):
            opt = p["stock/" + s]
            if opt in ("direct", "both"):
                terms["stock/direct/" + s] = {y: f.lag(s, 0)}
            if opt in ("lag", "both"):
                terms["stock/lag/" + s] = {y: f.twice(s, 0, b)}

        def flux(value, integrated, *, supply=False):
            x = {y: -dt * integrated}
            if u and not supply:
                x[u] = value
            return x

        if p["now"] == "on":
            terms["current"] = flux(data.instant, data.integral)
        if p["slow"] != "none":
            route = p["slow"]
            if route in ("serial", "supply"):
                terms[route] = flux(
                    data.slow, data.slow_integral, supply=route == "supply"
                )
            elif route == "parallel":
                terms[route] = flux(data.bypass, data.bypass_integral)
            elif route.startswith("other/"):
                s = route[6:]
                terms[route] = flux(f.lag(s, b), f.twice(s, 0, b))
            else:
                raise ValueError("Unsupported loss")
        return combine(data.model, linear(f, base, terms, (b,)))

    def candidates(self, p: Settings) -> Iterator[Prediction]:
        for a, b in permutations(RATES, 2):
            yield self.model(p, a, b)
