"""Predictive ODE families nested by current and historical dependence.

Only the design enters construction. Scores use whitened observations. No
coefficient or family is selected by the assessment responses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gammaincc

from scripts.graph_release import bayes
from scripts.graph_release.topology import Fact, Graph

from . import geometry

CLASSES = ("N", "C", "H")
MENUS = ("broad", "small", "no_memory")


def support(index: int) -> frozenset[Fact]:
    """Use the graph compiler's definitions of a path and dynamical memory."""
    g = Graph()
    if index >= 1:
        g |= Graph(edges=frozenset({("u", "y")}))
    if index == 2:
        g |= Graph(frozenset({"z"}), frozenset({("u", "z"), ("z", "y")}))
    return g.support(frozenset({"y"}))


@dataclass(frozen=True)
class Design:
    """Exact starts and exogenous inputs. Inputs have axes event, channel, time."""

    time: np.ndarray
    query: int
    a: np.ndarray
    b: np.ndarray
    sd: float
    unit: float
    rho: float = 0.0

    def __post_init__(self):
        if (
            self.time.ndim != 1
            or len(self.time) < 2
            or not np.all(np.diff(self.time) > 0)
            or self.a.ndim != 3
            or self.b.ndim != 3
            or not len(self.a)
            or not len(self.b)
            or self.a.shape[1:] != self.b.shape[1:]
            or self.a.shape[-1] != len(self.time)
            or type(self.query) is not int
            or not 0 <= self.query < self.a.shape[1]
            or min(self.sd, self.unit) <= 0
            or not abs(self.rho) < 1
            or not np.isfinite([self.sd, self.unit]).all()
            or not all(np.isfinite(x).all() for x in (self.a, self.b, self.time))
        ):
            raise ValueError("Require aligned finite design and declared scales")
        for a in (self.a, self.b):
            if not np.all(a[:, :, 0] == self.a[0, :, 0]):
                raise ValueError("Require common initial inputs for this bank")

    @property
    def steps(self) -> int:
        return len(self.time) - 1

    def time_unit(self) -> np.ndarray:
        return (self.time - self.time[0]) / (self.time[-1] - self.time[0])

    def levels(self) -> np.ndarray:
        x = np.concatenate([self.a, self.b], axis=0)
        v = x - x[:, :, :1]
        norm = np.max(np.abs(v), axis=(0, 2))
        return v / np.where(norm == 0, 1, norm)[None, :, None]

    def response(self, values: np.ndarray, *, fitting: bool) -> np.ndarray:
        """The tested bank uses a common known initial output, without initial noise."""
        expected = self.a if fitting else self.b
        y = np.asarray(values, float)
        if (
            y.shape != (len(expected), self.steps + 1)
            or not np.isfinite(y).all()
            or not np.all(y[:, 0] == y[0, 0])
        ):
            raise ValueError("Invalid response array or different output starts")
        return ((y[:, 1:] - y[:, :1]) / self.sd).ravel()


def filtered(t: np.ndarray, f: np.ndarray, rate: float) -> np.ndarray:
    """Exact z'=rate*(f-z), z(0)=0, under right-continuous held levels."""
    z = np.zeros_like(f, dtype=float)
    for j, fraction in enumerate(-np.expm1(-rate * np.diff(t))):
        z[:, j + 1] = z[:, j] + fraction * (f[:, j] - z[:, j])
    return z


def _block(f: np.ndarray) -> np.ndarray:
    return f[:, 1:].reshape(-1, f.shape[-1]) / np.sqrt(f.shape[-1])


def equations(d: Design, menu: str) -> tuple[np.ndarray, ...]:
    """Prior loadings for each graph. Every block has the same total gain variance."""
    if menu not in MENUS:
        raise ValueError("Unknown bank")
    x, t = d.levels(), d.time_unit()
    rates = (4,) if menu == "small" else (1, 4, 16)
    u = x[:, d.query]
    common = [np.tile(t[1:], len(x))[:, None]]
    for i in range(x.shape[1]):
        v = x[:, i]
        terms = [v]
        if menu != "small":
            terms.extend([v * v, np.tanh(2 * v)])
            if i == d.query:
                terms.extend(u * x[:, j] for j in range(x.shape[1]) if j != i)
        level = np.stack(terms, axis=2)
        memory = np.concatenate([filtered(t, level, r) for r in rates], axis=2)
        if i == d.query:
            response, state = _block(level), _block(memory)
        else:
            common.extend([_block(level), _block(memory)])
    base = np.hstack(common) * (d.unit / d.sd)
    direct = np.column_stack([base, response * (d.unit / d.sd)])
    if menu == "no_memory":
        return base, direct
    return base, direct, np.column_stack([direct, state * (d.unit / d.sd)])


@dataclass(frozen=True)
class Linear:
    """Square-root update of a Gaussian prior, reused across independent fits."""

    label: str
    qa: np.ndarray
    offset: float
    forecast: np.ndarray
    full_q: np.ndarray
    full_offset: float

    @classmethod
    def prepare(cls, d: Design, index: int, terms: np.ndarray) -> Linear:
        fit = len(d.a) * d.steps
        white = geometry.whiten(terms, d.steps, d.rho)
        p = terms.shape[1]
        q, r = np.linalg.qr(np.vstack([white[:fit], np.eye(p)]))
        both, full = np.linalg.qr(np.vstack([white, np.eye(p)]))
        return cls(
            CLASSES[index],
            q[:fit],
            -float(np.log(np.abs(r.diagonal())).sum()),
            solve_triangular(r.T, terms[fit:].T, lower=True).T,
            both[:-p],
            -float(np.log(np.abs(full.diagonal())).sum()),
        )

    def issue(self, a: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the weight coordinates of the conditional mean and log evidence."""
        pos = a @ self.qa
        return pos, self.offset + 0.5 * float(pos @ pos)

    def full(self, y: np.ndarray) -> np.ndarray:
        """Joint A and B log likelihood relative to the same noise-only model."""
        return self.full_offset + 0.5 * np.sum((y @ self.full_q) ** 2, axis=-1)

    def predictor(self, pos: np.ndarray) -> bayes.Branch:
        return bayes.Branch(
            self.label,
            support(CLASSES.index(self.label)),
            self.forecast @ pos,
            self.forecast,
        )


@dataclass(frozen=True)
class Bank:
    design: Design
    menu: str
    models: tuple[Linear, ...]
    basis: np.ndarray

    @classmethod
    def prepare(cls, d: Design, menu: str) -> Bank:
        xs = equations(d, menu)
        models = tuple(Linear.prepare(d, i, x) for i, x in enumerate(xs))
        # Keep all QR columns. Extra directions on a deficient design make
        # this a conservative test of an enlarged family, never a smaller one.
        q = np.linalg.qr(geometry.whiten(xs[-1], d.steps, d.rho))[0]
        return cls(d, menu, models, q)

    def issue(self, a: np.ndarray) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
        fit = geometry.whiten(a, self.design.steps, self.design.rho)
        if fit.shape != (len(self.design.a) * self.design.steps,):
            raise ValueError("Unexpected fitting panel")
        pos, logs = zip(*(m.issue(fit) for m in self.models), strict=True)
        return pos, bayes.normalize(np.asarray(logs))

    def audit(self, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
        """Separate the roster-relative posterior from the whole-family test."""
        d = self.design
        y = geometry.whiten(np.concatenate([a, b]), d.steps, d.rho)
        if a.shape != (len(d.a) * d.steps,) or b.shape != (len(d.b) * d.steps,):
            raise ValueError("Unexpected evidence dimension")
        post = bayes.normalize(np.asarray([m.full(y) for m in self.models]))
        df = len(y) - self.basis.shape[1]
        r = y - self.basis @ (self.basis.T @ y)
        p = float(gammaincc(df / 2, (r @ r) / 2)) if df else 1.0
        if not np.isfinite(p):
            raise ArithmeticError("Non-finite family diagnostic")
        return post, p
