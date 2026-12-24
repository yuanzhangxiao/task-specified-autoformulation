"""Filter and rank new causal columns after removing fitted output directions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import modes as m
from . import operators as op
from .records import Sample
from .signals import MODES

WIDTH = 6
PROTECTED = 4
ROWS = 1536


def rate_limits(n):
    return max(0.3 / n, 0.00001), 3.05


def frequencies(s: Sample):
    """Additional starts at response spectrum peaks. Ignore unknown future rows."""
    y = s.y - np.mean(s.y, axis=1, keepdims=True)
    power = np.mean(abs(np.fft.rfft(y, axis=1)) ** 2, axis=0)
    k = np.fft.rfftfreq(y.shape[1]) * 2 * np.pi
    lo, hi = rate_limits(y.shape[1])
    common = np.geomspace(2 * lo, hi, 12)
    peaks = []
    for i in np.argsort(-power):
        if lo <= k[i] <= hi and all(abs(np.log(k[i] / v)) > 0.06 for v in peaks):
            peaks.append(float(k[i]))
            if len(peaks) == 3:
                break
    return tuple(float(x) for x in common), tuple(peaks)


def grid(s: Sample, forms: dict):
    """Fixed spectral support for all arms, with optional extra static maps."""
    rates, peaks = frequencies(s)
    for (d, mode), operators in forms.items():
        seeds = (
            ((1.0, m.BASE_ZETA),)
            if mode in m.FIXED
            else tuple((k, m.BASE_ZETA) for k in rates)
        )
        if mode in m.DAMPED:
            seeds += tuple((k, 0.06) for k in peaks)
        for text in operators:
            scopes = (False,) if mode == "direct" or text == "X" else (False, True)
            valid = [a for a, _ in op.probes(text)]
            if not valid:
                continue
            scale = min(valid, key=lambda a: abs(np.log(a)))
            for after in scopes:
                for rate, zeta in seeds:
                    yield m.Term(d, mode, text, after, rate, scale, zeta)


@dataclass(frozen=True)
class Candidate:
    term: m.Term
    score: float
    positive: bool
    # Ordinal refers to a validated nomination, never its free text.
    sponsor: int = 0


@dataclass(frozen=True)
class Pool:
    terms: tuple[m.Term, ...]
    normalized: np.ndarray
    attempted: int

    def scores(self, q, residual) -> list[Candidate]:
        if not self.terms:
            return []
        num = self.normalized @ residual
        den = 1 - np.sum((self.normalized @ q) ** 2, axis=1)
        score = np.divide(num * num, den, out=np.zeros_like(num), where=den > 1e-8)
        # Retain distinct rate starts until after checking the prediction.
        return [
            Candidate(self.terms[i], float(score[i]), bool(num[i] > 0))
            for i in np.argsort(-score, kind="stable")
            if den[i] > 1e-8
        ]


def collect(s: Sample, signals: dict, indices, forms: dict) -> Pool:
    terms = []
    columns = []
    attempts = 0
    for t in grid(s, forms):
        attempts += 1
        try:
            col = m.column(signals[t.driver], t).ravel()[indices]
        except (ValueError, ArithmeticError):
            continue
        norm = np.linalg.norm(col)
        if norm <= 1e-12:
            continue
        terms.append(t)
        columns.append(col / norm)
    data = np.array(columns) if columns else np.empty((0, len(indices)))
    return Pool(tuple(terms), data, attempts)


def unique_top(rows, n):
    keep = {}
    for c in rows:
        keep.setdefault(c.term.choice, c)
        if len(keep) >= n:
            break
    return list(keep.values())


def invites(base: list[Candidate], extra: list[Candidate], states: list, n: int):
    """The LLM affects priority only. It cannot exclude an ordinary model."""
    shared = unique_top(base, PROTECTED)
    in_use = {c.term.choice for c in shared}
    alternatives = []
    for j, s in enumerate(states, 1):
        role = s["driver"], s["mode"]
        route = [
            r
            for r in base + extra
            if r.term.role == role and r.term.choice not in in_use
        ]
        for row in sorted(route, key=lambda r: -r.score):
            profile = m.pulse(row.term, 1.0 if row.positive else -1.0, n)
            if m.agrees(s, profile):
                alternatives.append(Candidate(row.term, row.score, row.positive, j))
                break
    priority = sorted(alternatives, key=lambda r: -r.score)[: WIDTH - PROTECTED]
    return unique_top(shared + priority + base, WIDTH)


class Screening:
    """Cache raw columns shared across arms. All post-fit comparisons use full rows."""

    def __init__(self, s: Sample):
        self.signals = m.controls(s.x, s.rms)
        self.sample = s
        self.indices = np.linspace(0, s.y.size - 1, min(ROWS, s.y.size), dtype=int)
        self.base = collect(
            s,
            self.signals,
            self.indices,
            {(k, kind): op.NATIVE for k in self.signals for kind in ("direct", *MODES)},
        )

    def extras(self, items):
        return collect(self.sample, self.signals, self.indices, items)

    def rank(self, terms, states, additional):
        seen = m.matrix(self.signals, terms)[self.indices, :]
        q = np.linalg.qr(seen, mode="reduced")[0]
        y = self.sample.y.ravel()[self.indices]
        err = y - q @ (q.T @ y)
        base = self.base.scores(q, err)
        extra = additional.scores(q, err)
        return invites(base, extra, states, self.sample.x.shape[1])
