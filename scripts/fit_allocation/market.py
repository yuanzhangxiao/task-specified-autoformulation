"""Two on-demand fitting searches, one shared budget and no future results."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Protocol

from scripts.transfer_hybrid import fit, modes, profile, screen

D, H = 0, 1
WIDTH = screen.WIDTH
BUDGET = WIDTH * fit.DEPTH
Key = tuple[tuple[modes.Term, ...], modes.Term]


@dataclass(frozen=True)
class Offer:
    """A request that can be constructed before doing its nonlinear fit."""

    key: Key
    estimated_sse: float
    sponsor: int = 0

    def __post_init__(self):
        if not isfinite(self.estimated_sse) or self.estimated_sse < 0:
            raise ValueError("Invalid projected loss")


@dataclass(frozen=True)
class Paid:
    value: fit.Hypothesis | None
    calls: int
    invalid: int

    def __post_init__(self):
        if not 0 <= self.invalid <= self.calls <= profile.LIMIT or self.calls == 0:
            raise ValueError("Invalid fitting charge")
        if self.value and any(
            not (isfinite(x) and x >= 0)
            for x in (self.value.fit_loss, self.value.selection)
        ):
            raise ValueError("Nonfinite candidate score")


class Backend(Protocol):
    null: fit.Hypothesis

    def quote(self, side: int, base: tuple) -> tuple[Offer, ...]:
        """Rank one round at the current paid parent."""
        ...

    def buy(self, key: Key, cap: int | None = None) -> Paid:
        """Return only the trials that can be charged."""
        ...


@dataclass(frozen=True)
class Charge:
    side: int
    slot: int
    offer: Offer
    paid: Paid
    hypothesis: fit.Hypothesis | None


@dataclass(frozen=True)
class Signals:
    """A small, declared set of observable questions at an allocation boundary."""

    guided_leads: bool
    guided_projects_better: bool
    stalled: bool
    fitting_agrees: bool

    def bits(self) -> int:
        return sum(int(getattr(self, n)) << i for i, n in enumerate(QUESTIONS))


QUESTIONS = tuple(Signals.__annotations__)


class Cursor:
    """Walk in the exact order of one search, even when the other pays."""

    def __init__(self, backend: Backend, side: int):
        self.side = side
        self.backend = backend
        self.parent = backend.null
        self.position = 0
        self.depth = 0
        self.index = 0
        self.offers = ()
        self.valid = []
        self.best = self.parent.selection

    def peek(self) -> Offer | None:
        if self.depth >= fit.DEPTH:
            return None
        if not self.offers:
            self.offers = self.backend.quote(self.side, self.parent.terms)
            if not self.offers:
                self.depth = fit.DEPTH
                return None
            if len(self.offers) > WIDTH or any(
                v.key[0] != self.parent.terms for v in self.offers
            ):
                raise ValueError("Inconsistent round")
        return self.offers[self.index]

    def consume(self, paid: Paid):
        o = self.peek()
        if o is None:
            raise ValueError("Exhausted")
        v = paid.value
        if v is not None:
            if (
                v.terms[:-1] != self.parent.terms
                or v.terms[-1].choice != o.key[1].choice
            ):
                raise ValueError("Unrelated candidate")
            z = replace(
                v,
                branch=self.depth * WIDTH + self.index + 1,
                origins=(*self.parent.origins, o.sponsor),
            )
            self.valid.append(z)
            self.best = min(self.best, v.selection)
        self.position += 1
        self.index += 1
        if self.index == len(self.offers):
            if self.valid:
                self.parent = min(
                    self.valid, key=lambda z: (z.fit_loss, z.cost, z.branch)
                )
            self.valid = []
            self.index = 0
            self.depth += 1
            self.offers = ()


def guided_better(left: Offer | None, right: Offer | None) -> bool:
    """Minimize projected RSS over the two offered initializations. Ties go to D."""
    return right is not None and (
        left is None or right.estimated_sse < left.estimated_sse
    )


def improves(new: float, old: float) -> bool:
    return new + fit.tolerance(new) < old


def signals(
    d: float, h: float, project: bool, old: float, best: float, leader: float
) -> Signals:
    return Signals(
        improves(h, d), project, not improves(best, old), not improves(best, leader)
    )


class Market:
    """Only this object can pay for a fit. Decisions receive offers and scores."""

    def __init__(self, backend: Backend):
        self.backend = backend
        self.cursors = tuple(Cursor(backend, i) for i in (D, H))
        self.paid: dict[Key, Paid] = {}
        self.log: list[Charge] = []
        self.calls = 0
        self.options = [backend.null]
        self.best = backend.null.selection
        self.previous = self.best
        self.trace = []

    def peek(self, side: int):
        c = self.cursors[side]
        while (o := c.peek()) is not None and o.key in self.paid:
            c.consume(self.paid[o.key])
        return o

    def fronts(self):
        return (self.peek(D), self.peek(H))

    def question(self) -> Signals:
        left, right = self.fronts()
        leader = min(self.options, key=lambda z: (z.fit_loss, z.cost, z.selection))
        return signals(
            self.cursors[D].best,
            self.cursors[H].best,
            guided_better(left, right),
            self.previous,
            self.best,
            leader.selection,
        )

    def step(self, side: int, cap: int | None = None) -> bool:
        """Spend one distinct fit. A charge is never made on a duplicate."""
        if (
            side not in (D, H)
            or len(self.log) >= BUDGET
            or (cap is not None and cap < 1)
        ):
            raise ValueError("Invalid allocation")
        o = self.peek(side)
        if o is None:
            side = 1 - side
            o = self.peek(side)
        if o is None:
            return False
        c = self.cursors[side]
        bill = self.backend.buy(o.key, cap)
        if cap is not None and bill.calls > cap:
            raise ValueError("Parameter budget exceeded")
        self.paid[o.key] = bill
        self.calls += bill.calls
        item = None
        if bill.value is not None:
            item = replace(
                bill.value,
                origins=(*c.parent.origins, o.sponsor),
                branch=len(self.log) + 1,
            )
            self.options.append(item)
            self.best = min(self.best, item.selection)
        self.log.append(Charge(side, c.depth * WIDTH + c.index + 1, o, bill, item))
        c.consume(bill)
        return True


def race(s: Market, leader: int | None) -> tuple[int, int | None]:
    """Complete both menus on a common parent. Commit at the first fork."""
    if leader is not None:
        return leader, leader
    left, right = s.fronts()
    d, h = s.cursors
    if left is None or right is None:
        return int(left is None), int(left is None)
    if d.depth != h.depth:
        return int(d.depth > h.depth), None
    if d.parent.terms == h.parent.terms:
        return D, None
    # Compare the parents that would actually generate the next rounds.
    lead = fit.best_list([d.parent, h.parent])[0]
    chosen = H if lead is h.parent else D
    s.trace.append({"at": len(s.log), "leader": chosen, "depth": d.depth})
    return chosen, chosen


def execute(backend: Backend, policy: dict, *, limit: int | None = None) -> Market:
    """Run a static split, a local one-step rule or a feedback tree from scratch."""
    if limit is not None and limit < 1:
        raise ValueError("Missing trial allowance")
    s = Market(backend)
    node = policy
    leader = None
    for i in range(BUDGET):
        if limit is not None and s.calls == limit:
            break
        if "split" in policy:
            if type(policy["split"]) is not int or not 0 <= policy["split"] <= BUDGET:
                raise ValueError("Invalid fixed split")
            side = D if i < policy["split"] else H
        elif policy == {"race": True}:
            side, leader = race(s, leader)
        elif policy == {"local": True}:
            side = int(guided_better(*s.fronts()))
        else:
            if i % WIDTH == 0:
                if i:
                    node = node["next"]
                bit = None
                if "ask" in node:
                    q = node["ask"]
                    if not i or q not in QUESTIONS:
                        raise ValueError("Invalid observation")
                    bit = getattr(s.question(), q)
                    node = node["yes" if bit else "no"]
                if type(node["d"]) is not int or not 0 <= node["d"] <= WIDTH:
                    raise ValueError("Invalid block")
                s.trace.append({"at": i, "test": bit, "d": node["d"]})
                s.previous = s.best
            side = D if i % WIDTH < node["d"] else H
        if not s.step(side, None if limit is None else limit - s.calls):
            break
    if limit is not None and s.calls != limit:
        raise ValueError("Insufficient trial prefix")
    return s
