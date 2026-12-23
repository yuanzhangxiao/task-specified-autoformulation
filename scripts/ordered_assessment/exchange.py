"""Two ordered tests of whole-event exchangeability under matched interventions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations, product
from math import factorial, floor, log, prod

import numpy as np

from . import bank, ordered, predictive, storage

CFG = "703a681bbf68a1e49e2f378842a21f63ee6ff51fc3bf80aedca9985f533d404b"


def settings():
    return storage.read(storage.FILE.with_name("phase_c_ordered_exchange_v1.json"), CFG)


@dataclass(frozen=True)
class Matches:
    """Design-only groups and two nested masks on their observation windows."""

    groups: tuple[tuple[int, ...], ...]
    full: np.ndarray
    lag: np.ndarray

    @classmethod
    def build(cls, design: bank.Design):
        x = design.b
        q = x[:, design.query, 1:]
        other = np.delete(x, design.query, axis=1)
        grouped = defaultdict(list)
        for i, histories in enumerate(other):
            grouped[tuple(histories.ravel())].append(i)
        groups = []
        full = np.zeros_like(q, bool)
        lag = full.copy()
        for indices in grouped.values():
            differ = (q[indices] != q[indices[0]]).any(axis=0)
            if differ.any():
                groups.append(tuple(indices))
                full[indices] = np.logical_or.accumulate(differ)
                lag[indices] = full[indices] & ~differ
        return cls(tuple(groups), full, lag)

    @property
    def size(self):
        return prod(factorial(len(g)) for g in self.groups)

    def orders(self, cfg: dict, rng: np.random.Generator):
        """Identity first. Exact product group or fresh iid uniform permutations."""
        exact = self.size <= cfg["exact_through"]
        n = self.size if exact else cfg["sampled_size"]
        result = np.tile(np.arange(len(self.full)), (n, 1))
        if exact:
            for k, items in enumerate(product(*(permutations(g) for g in self.groups))):
                for g, order in zip(self.groups, items, strict=True):
                    result[k, list(g)] = order
        else:
            for g in self.groups:
                result[1:, list(g)] = rng.permuted(np.tile(g, (n - 1, 1)), axis=1)
        return result

    def center(self, x: np.ndarray, *, history: bool):
        """Keep just within-group differences on the fixed mask, event-major."""
        mask = self.lag if history else self.full
        if x.ndim not in {1, 2} or len(x) != mask.size or not np.isfinite(x).all():
            raise ValueError("Invalid conditional sample")
        a = np.asarray(x, float).copy().reshape(*mask.shape, -1)
        # Set discarded entries to literal zeros before any arithmetic.
        a[~mask] = 0.0
        for g in self.groups:
            i = list(g)
            # Identical summation order for every member of the permutation orbit.
            a[i] -= np.sort(a[i], axis=0).mean(axis=0)
        return a.reshape(x.shape)


def mark(values: np.ndarray, k: int) -> np.ndarray:
    """Conservative cutoff including the observed assignment in the denominator."""
    if not 0 <= k < len(values) or values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Invalid permutation scores or capacity")
    return ordered._top(values, k) if k else np.zeros(len(values), bool)


def allocate(log_c: np.ndarray, log_h: np.ndarray, lag: np.ndarray, k: int):
    if log_c.shape != log_h.shape or lag.shape != log_c.shape:
        raise ValueError("Different assignments")
    bonus = mark(lag, k)
    scores = np.logaddexp(log_c, log_h + log(2) * bonus)
    ordinary = np.logaddexp(log_c, log_h)

    def decide(v):
        return mark(v, k).astype(np.int8) * (1 + bonus)

    return decide(scores), decide(ordinary), scores


@dataclass(frozen=True)
class Likelihood:
    linear: np.ndarray
    integrated: predictive.Ratio

    @classmethod
    def prepare(cls, linear):
        return cls(linear, predictive.Ratio.build(linear))

    def score(self, pos: np.ndarray, rows: np.ndarray, point: bool):
        """Evaluate the working likelihood on the centered subspace."""
        if point:
            mu = self.linear @ pos
            return rows @ mu - 0.5 * (mu @ mu)
        return self.integrated.scores(pos, rows)


@dataclass(frozen=True)
class OrderTest:
    groups: Matches
    numerator: tuple[Likelihood, ...]
    alpha: float

    @classmethod
    def prepare(cls, m: bank.Bank, cfg: dict):
        if m.menu != cfg["working_family"] or len(m.models) != 3:
            raise ValueError("Different working family")
        match = Matches.build(m.design)
        functions = tuple(
            Likelihood.prepare(match.center(m.models[i].forecast, history=lag))
            for i, lag in ((1, False), (2, False), (2, True))
        )
        return cls(match, functions, cfg["alpha"])

    def contrasts(self, b: np.ndarray, orders: np.ndarray, *, lag: bool):
        data = self.groups.center(b, history=lag).reshape(self.groups.full.shape)
        return data[orders].reshape(len(orders), -1)

    def compare(
        self, b: np.ndarray, pos: tuple, weights: np.ndarray, orders: np.ndarray
    ):
        """Only equal-input times enter the memory comparison."""
        n = len(orders)
        cap = floor(n * self.alpha)
        if not cap:
            return {
                "permutation": 0,
                "point": 0,
                "separate": 0,
                "rank": None,
                "history_rank": None,
            }
        c, h, z = self.numerator
        weights = weights - np.logaddexp(weights[1], weights[2])
        full = self.contrasts(b, orders, lag=False)
        past = self.contrasts(b, orders, lag=True)

        def arrays(point):
            current = c.score(pos[1], full, point) + weights[1]
            response = h.score(pos[2], full, point) + weights[2]
            memory = z.score(pos[2], past, point)
            return *allocate(current, response, memory, cap), memory

        d, base, s, r = arrays(False)
        point = arrays(True)[0]
        return {
            "permutation": int(d[0]),
            "separate": int(base[0]),
            "point": int(point[0]),
            "rank": int(np.sum(s >= s[0])),
            "history_rank": int(np.sum(r >= r[0])) if self.groups.lag.any() else None,
        }


def decide(m, test: OrderTest, a, b, orders, rng):
    pos, w = m.bank.issue(a)
    result = test.compare(b, pos, w, orders)
    result["diagonal"] = m.test.decide(b, pos, w, rng)["ordered"]
    return result
