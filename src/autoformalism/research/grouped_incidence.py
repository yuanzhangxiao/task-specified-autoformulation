"""Small age-rate models evaluated by the project's restricted ODE engine.

Age replaces time. The auxiliary integral is only for bin averaging. It is
neither a cumulative probability nor a second biological compartment.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import least_squares
from scipy.special import kl_div
from scipy.stats import qmc

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.trajectory_function_fitting import _Rollout


@dataclass(frozen=True)
class Bands:
    """Nonoverlapping equal-width age bins with event counts and person-time."""

    cases: np.ndarray
    exposure: np.ndarray
    start: int = 5  # Number of five-year bins before this sample

    def __post_init__(self):
        c, e = self.cases, self.exposure
        if c.ndim != 1 or c.shape != e.shape or not len(c) or self.start < 0:
            raise ValueError("Expected matching counts and exposures")
        if not np.isfinite([c, e]).all() or (c < 0).any() or (e <= 0).any():
            raise ValueError("Invalid counts or exposures")
        if (c % 1 != 0).any():
            raise ValueError("Event counts must be integers")

    def subset(self, lo: int, hi: int) -> Bands:
        if not 0 <= lo < hi <= len(self.cases):
            raise ValueError("Invalid bin range")
        return Bands(self.cases[lo:hi], self.exposure[lo:hi], self.start + lo)

    @property
    def observed(self) -> np.ndarray:
        return self.cases / self.exposure * 1e5

    def expected(self, rates: np.ndarray) -> np.ndarray:
        """Expected counts, assuming uniform person-time inside each bin."""
        bins = rates[self.start : self.start + len(self.cases)]
        if (
            bins.shape != self.cases.shape
            or (bins <= 0).any()
            or not np.isfinite(bins).all()
        ):
            raise ValueError("Invalid predicted rates")
        return self.exposure * bins / 1e5

    def scale(self, rates: np.ndarray) -> float:
        """Profile the common multiplicative scale out of the Poisson likelihood."""
        if self.cases.sum() == 0:
            raise ValueError("No events for scale estimation")
        return float(self.cases.sum() / self.expected(rates).sum())

    def residuals(self, rates: np.ndarray) -> np.ndarray:
        mu = self.expected(rates)
        return np.sign(mu - self.cases) * np.sqrt(
            np.maximum(2 * kl_div(self.cases, mu), 0)
        )


@dataclass(frozen=True)
class Candidate:
    name: str
    supply: str | None
    factor: str
    bounds: dict[str, tuple[float, float]]

    def compile(self, substeps: int = 40) -> _Rollout:
        """Compile the normalized shape. All expressions are fixed by the grammar."""
        if substeps < 1:
            raise ValueError("Expected positive substeps")
        equations = {"integral": "rate", "rate": self.factor}
        sources = {"integral": ["rate"], "rate": ["t"]}
        if self.supply:
            equations["pool"] = f"{self.supply} - rate"
            equations["rate"] = f"pool * ({self.factor})"
            symbols = RestrictedParser().parse(self.factor, location="factor").symbols
            sources["rate"] = ["pool", "t"] if "t" in symbols else ["pool"]
            sources["pool"] = ["t", "rate"]
        initial = dict.fromkeys(equations.keys() - {"rate"}, "0")
        graph = {
            "variable_types": dict.fromkeys(initial, "differential")
            | {"rate": "algebraic"},
            "sources": sources,
            "initializers": {key: {"mode": "shared_parameter"} for key in initial},
        }
        formula = {
            "equations": equations,
            "initializers": initial,
            "parameters": {key: (lo + hi) / 2 for key, (lo, hi) in self.bounds.items()},
        }
        return _Rollout(graph, formula, ["integral"], substeps)


def candidates() -> list[Candidate]:
    """Cross two supplies with three conversion laws and add two direct curves."""
    power = "exp(m * log((t + 1e-10) / 50))"
    result = [
        Candidate("power", None, power, {"m": (0.2, 10)}),
        Candidate(
            "logistic",
            None,
            "1 / (1 + exp(slope * (center - t)))",
            {"slope": (0.005, 0.3), "center": (20, 100)},
        ),
    ]
    factors = {
        "constant": ("exp(b)", {}),
        "power": ("exp(b) + exp(c + p * log((t + 1e-10) / 100))", {"p": (1, 12)}),
        "exponential": ("exp(b) + exp(c + g * (t / 100 - 1))", {"g": (1, 18)}),
    }
    for supply, expr in (("linear", "t / 50"), ("free", power)):
        for conversion, (factor, extra) in factors.items():
            bounds = {"b": (-10, -1)}
            if extra:
                bounds.update({"c": (-8, 1.6), **extra})
            if supply == "free":
                bounds["m"] = (0.5, 4)
            result.append(Candidate(f"{supply}-{conversion}", expr, factor, bounds))
    return result


def _record(model: _Rollout, stop: int):
    row = SimpleNamespace(
        time=np.arange(stop + 1) * 5.0,
        targets={},
        inputs={},
        auxiliaries={},
        covariates={},
    )
    return model.record(row)


def _rates(model: _Rollout, record, x: np.ndarray) -> np.ndarray:
    [(values, _)] = model.run([record], x)
    return np.diff(values[0]) / 5


def predict(model: _Rollout, params: dict, stop: int = 20) -> np.ndarray:
    """Average rates per 100,000 person-years up to age 5 * stop."""
    x = np.array([params[name] for name in model.parameters])
    return params["scale"] * _rates(model, _record(model, stop), x)


def fit(candidate: Candidate, model: _Rollout, data: Bands, starts: int = 8) -> dict:
    """Fit against the supplied bands alone with deterministic multistart."""
    record = _record(model, data.start + len(data.cases))
    low, high = np.array([candidate.bounds[n] for n in model.parameters]).T

    def objective(x):
        r = _rates(model, record, x)
        return data.residuals(r * data.scale(r))

    grid = qmc.Halton(len(low), scramble=False)
    grid.fast_forward(1)
    results = [
        least_squares(objective, x, bounds=(low, high), max_nfev=300)
        for x in qmc.scale(grid.random(starts), low, high)
    ]
    usable = [r for r in results if r.success and np.isfinite(r.cost)]
    if not usable:
        raise RuntimeError(f"No converged fit for {candidate.name}")
    best = min(usable, key=lambda r: r.cost)
    params = dict(zip(model.parameters, best.x.tolist(), strict=True))
    params["scale"] = data.scale(_rates(model, record, best.x))
    return {
        "params": params,
        "deviance": float(2 * best.cost),
        "converged": len(usable),
        "starts": starts,
        "at_bound": [
            n for n, b in zip(model.parameters, best.active_mask, strict=True) if b
        ],
    }
