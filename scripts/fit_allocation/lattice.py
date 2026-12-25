"""Exhaustive counterfactuals on prior training receipts for two fixed searches.

No policy acting on a new task receives this table. It is also used after
selection to quantify the unattainable look-ahead advantage on internal error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import market as a
from .profiles import Archive

ROUNDS = a.BUDGET // a.WIDTH
ACTIONS = a.WIDTH + 1


@dataclass(frozen=True)
class State:
    pending: tuple[int, int]
    lows: tuple[float, float]
    best: float
    leader: float
    project: bool
    position: tuple[int, int]

    def bits(self, previous: float) -> int:
        return a.signals(
            *self.lows, self.project, previous, self.best, self.leader
        ).bits()


@dataclass(frozen=True)
class World:
    signals: tuple[np.ndarray, ...]
    reserve: np.ndarray
    splits: np.ndarray


def block_address(parts: tuple[int, ...]) -> int:
    v = 0
    for k in parts:
        v = v * ACTIONS + k
    return v


def blocks(k: int) -> tuple[int, ...]:
    return tuple(max(0, min(a.WIDTH, k - i * a.WIDTH)) for i in range(ROUNDS))


class Lattice:
    """The funded union of two prefixes is a sufficient state for these tests."""

    def __init__(self, archive: Archive):
        self.scores = [archive.null]
        self.tracks = []
        self.cache = {}
        self.moves = {}
        index = {}
        for track in archive.tracks:
            bits = []
            for o in track:
                if o.key not in index:
                    index[o.key] = 1 << (len(self.scores) - 1)
                    self.scores.append(archive.buy(o.key).value)
                bits.append((index[o.key], o))
            self.tracks.append(bits)
        self.union = len(index)

    def state(self, mask: int) -> State:
        if mask in self.cache:
            return self.cache[mask]
        heads = []
        losses = []
        pos = []
        init = self.scores[0]
        leader = (init.fit_loss, init.cost, init.selection)
        for track in self.tracks:
            low = init.selection
            count = 0
            front = (0, None)
            for bit, offer in track:
                if not mask & bit:
                    front = bit, offer
                    break
                count += 1
                item = self.scores[bit.bit_length()]
                if item is not None:
                    low = min(low, item.selection)
                    leader = min(leader, (item.fit_loss, item.cost, item.selection))
            heads.append(front)
            losses.append(low)
            pos.append(count)
        left, right = heads
        node = State(
            (left[0], right[0]),
            tuple(losses),
            min(losses),
            leader[-1],
            a.guided_better(left[1], right[1]),
            tuple(pos),
        )
        self.cache[mask] = node
        return node

    def step(self, mask: int, side: int) -> int:
        pending = self.state(mask).pending
        return mask | (pending[side] or pending[1 - side])

    def advance(self, mask: int, ordinary: int, total: int) -> int:
        """A block action first buys ordinary fits, then guided ones."""
        key = mask, ordinary, total
        if key not in self.moves:
            for i in range(total):
                mask = self.step(mask, int(i >= ordinary))
            self.moves[key] = mask
        return self.moves[key]

    def world(self) -> World:
        """Arrays are indexed by the previous action word in base WIDTH + 1."""
        frontier = [(0, 0.0)]
        signals = []
        for _ in range(ROUNDS):
            signals.append(
                np.array([self.state(m).bits(p) for m, p in frontier], dtype=np.uint8)
            )
            frontier = [
                (self.advance(m, k, a.WIDTH), self.state(m).best)
                for m, _ in frontier
                for k in range(ACTIONS)
            ]
        reserve = np.array([self.state(m).best for m, _ in frontier])
        splits = np.array(
            [reserve[block_address(blocks(k))] for k in range(a.BUDGET + 1)]
        )
        endpoints = {self.advance(0, k, a.BUDGET) for k in range(a.BUDGET + 1)}
        if endpoints != {m for m, _ in frontier} or min(splits) != min(
            splits[0], splits[-1]
        ):
            raise ValueError("Prefix union or minimum identity failed")
        return World(tuple(signals), reserve, splits)
