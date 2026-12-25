"""Apply the frozen numerical constructor to one requested edit at a time."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts.transfer_hybrid import fit, modes, operators, profile
from scripts.transfer_hybrid.records import Training
from scripts.transfer_hybrid.screen import ROWS

from .market import WIDTH, D, Key, Offer, Paid


def rss(signals: dict, target: np.ndarray, indices: np.ndarray, base: tuple) -> float:
    """Parent residual sum of squares using the exact rows of the screen."""
    x = modes.matrix(signals, base)[indices, :]
    q = np.linalg.qr(x, mode="reduced")[0]
    y = target.ravel()[indices]
    res = y - q @ (q.T @ y)
    return float(res @ res)


def initial(engine: fit.Engine) -> fit.Hypothesis:
    train = engine.training
    return fit.Hypothesis(
        (),
        (engine.null,),
        (),
        fit.loss(train.y, engine.null, engine.variance),
        fit.loss(engine.full.y[engine.mask], engine.null, engine.variance),
        0,
    )


class Live:
    """A single comparison may reuse numerical work. No other results are visible."""

    def __init__(self, engine: fit.Engine, proposal: fit.Proposal):
        self.engine = engine
        self.proposal = proposal
        self.null = initial(engine)
        self._menus: dict[tuple, tuple[Offer, ...]] = {}
        self._extra = {}
        self._cache = {}

    def quote(self, side: int, base: tuple) -> tuple[Offer, ...]:
        idx = (side, base)
        if idx not in self._menus:
            s = self.engine.screening
            p = fit.EMPTY if side == D else self.proposal
            if side not in self._extra:
                self._extra[side] = s.extras(operators.review(p.states, p.groups)[0])
            parent = rss(s.signals, s.sample.y, s.indices, base)
            choices = s.rank(base, p.states, self._extra[side])
            self._menus[idx] = tuple(
                Offer((base, c.term), max(0.0, parent - c.score), c.sponsor)
                for c in choices
            )
        return self._menus[idx]

    def buy(self, key: Key, cap: int | None = None) -> Paid:
        """Each request is charged in full within each policy, even on cache hits."""
        e = self.engine
        base, term = key
        if key not in e.solved:
            if cap is not None:
                raise ValueError("Trial matching requires a charged profile")
            if base not in e.steps:
                e.steps[base] = profile.Projection(
                    e.screening.signals, base, e.training.y
                )
            e.solved[key] = profile.search(e.steps[base], term, e.training.x.shape[1])
        full = e.solved[key]
        count = full.evaluations if cap is None else min(cap, full.evaluations)
        memo = (key, count)
        if memo not in self._cache:
            trial = full if count == full.evaluations else full.prefix(count)
            h = e._candidate(trial, base, (), 0)
            self._cache[memo] = Paid(h, trial.evaluations, trial.invalid)
        return self._cache[memo]


class Archive:
    """Rebuild offers for planning on past tasks. No new fit or outer score."""

    def __init__(self, data: Training, ordinary: dict, guided: dict):
        if ordinary["null"] != guided["null"]:
            raise ValueError("Different starting models")
        self.null = fit.as_hypothesis(ordinary["null"])
        self._menus = {}
        self._cache = {}
        sample, _ = data.split()
        xs = modes.controls(sample.x, sample.rms)
        idx = np.linspace(0, sample.y.size - 1, min(ROWS, sample.y.size), dtype=int)
        self.tracks = []
        for side, source in enumerate((ordinary, guided)):
            base = ()
            track = []
            entries = source["fits"]
            for start in range(0, len(entries), WIDTH):
                parent = rss(xs, sample.y, idx, base)
                offers = []
                valid = []
                for i, v in enumerate(entries[start : start + WIDTH], start + 1):
                    if v["slot"] != i:
                        raise ValueError("Inconsistent prefix")
                    key = base, modes.Term(**v["initial"])
                    offer = Offer(key, max(0.0, parent - v["projection"]), v["sponsor"])
                    result = None
                    if v["candidate"] is not None:
                        h = fit.as_hypothesis(v["candidate"])
                        if h.terms[:-1] != base or h.terms[-1].choice != key[1].choice:
                            raise ValueError("Different fitted parent")
                        valid.append(h)
                        result = replace(h, origins=(), branch=0)
                    paid = Paid(result, v["calls"], v["invalid"])
                    if self._cache.setdefault(key, paid) != paid:
                        raise ValueError("Shared fit differs across searches")
                    offers.append(offer)
                    track.append(offer)
                if self._menus.setdefault((side, base), tuple(offers)) != tuple(offers):
                    raise ValueError("Different offers for the same parent")
                if valid:
                    base = min(
                        valid, key=lambda z: (z.fit_loss, z.cost, z.branch)
                    ).terms
            self.tracks.append(tuple(track))

    def quote(self, side: int, base: tuple):
        return self._menus.get((side, base), ())

    def buy(self, key: Key, cap: int | None = None) -> Paid:
        if cap is not None:
            raise ValueError("A trial prefix needs the original numerical backend")
        return self._cache[key]
