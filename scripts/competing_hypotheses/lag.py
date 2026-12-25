"""Competing explanations of a regulated flux, including parallel paths."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from scripts.graph_release.topology import Graph

from .generation import Axis, Settings


@dataclass(frozen=True)
class Cascade:
    """Regulator R, intermediary Z, loss D and an opposing supply to a stock.

    The primitive requires R'=f-aR+h and Z'=R-bZ in deviations from a common
    initial reference. f is the sum of shared upstream terms. h is a designed,
    regulator-only perturbation. All variables have zero start in these
    coordinates. An instantaneous R effect is optional in every context.
    """

    regulator: str
    loss: str
    stock: str
    shared: tuple[str, ...]
    exclusive: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        names = (self.regulator, self.loss, self.stock, *self.shared, *self.exclusive)
        if len(set(names)) != len(names) or not all(names):
            raise ValueError("Cascade nodes must be distinct")

    def axes(self, *, substitutes: tuple[str, ...] = ()) -> tuple[Axis, ...]:
        """Replace the lag, preserving every independent current/driver choice."""
        if not set(substitutes) <= set(self.shared):
            raise ValueError("Unknown shared driver")
        more = ("supply",)
        if self.shared:
            more += ("parallel",)
        more += tuple(f"other/{s}" for s in substitutes)
        return (Axis("slow", ("none", "serial"), more), Axis("now", ("off", "on")))

    def route(self, p: Settings) -> Graph:
        """Only construct the requested mechanism. Upstream edges are caller-owned."""
        slow, now = p["slow"], p["now"]
        r, d, y = self.regulator, self.loss, self.stock
        states = {r, y}
        edges = set()
        if now not in ("off", "on"):
            raise ValueError("Unknown current rule")
        if now == "on":
            edges.add((r, d))
        if slow in ("serial", "supply"):
            states.add("@lag")
            edges.update(((r, "@lag"), ("@lag", d if slow == "serial" else y)))
        elif slow == "parallel" and self.shared:
            states.add("@parallel")
            edges.update((s, "@parallel") for s in self.shared)
            edges.update(((r, d), ("@parallel", d)))
        elif slow.startswith("other/") and slow[6:] in self.shared:
            states.add("@other")
            edges.update(((slow[6:], "@other"), ("@other", d)))
        elif slow != "none":
            raise ValueError("Unknown route or absent upstream source")
        if any(dest == d for _, dest in edges):
            edges.add((d, y))
        return Graph(frozenset(states), frozenset(edges))


def parallel(
    r: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
    *,
    a: float,
    b: float,
    exclusive_active: bool,
) -> np.ndarray:
    """Realize zero-start Z with current R and V'=f-bV instead of R→Z.

    Q=(R-V)/(b-a) obeys Q'=R-bQ+h/(b-a). Without a regulator-specific
    intervention use the proved identity after a numerical closure check.
    Equal rates need a repeated-pole realization outside this primitive.
    """
    if not all(isfinite(k) and k > 0 for k in (a, b)) or a == b:
        raise ValueError("Require distinct positive rates")
    if (
        r.shape != v.shape
        or r.shape != z.shape
        or not all(np.isfinite(x).all() for x in (r, v, z))
    ):
        raise ValueError("Invalid cascade traces")
    q = (r - v) / (b - a)
    if not np.isfinite(q).all():
        raise ArithmeticError("Unrepresentable substitution")
    if exclusive_active:
        return q
    if not np.allclose(q, z, rtol=5e-10, atol=1e-11):
        raise ArithmeticError("Independent substitution inconsistent with flow")
    return z
