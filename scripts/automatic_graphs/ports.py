"""A finite graph search for balances with transport, production and exchange.

All variables passed to the equations are dimensionless. Separate gains
convert each measured channel to a contribution, even when units are absent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all.issue import validate


def design(contract: dict, rows: list[dict]) -> dict:
    """Training-only scales and channel order. Never rank by spelling."""
    if contract["family"] != "balance" or len(rows) < 2:
        raise ValueError("Expected a balance and at least two trajectories")
    target = contract["target"]
    events = [inputs(r) for r in rows]
    layout = {k: sorted(v) for k, v in events[0].items() if k != "time"}
    if (
        layout["initial"] != [target]
        or layout["inputs"] != sorted(contract["drivers"])
        or layout["auxiliaries"] != sorted(contract["auxiliaries"])
        or layout["covariates"]
    ):
        raise ValueError("Different roles")
    for event in events:
        validate(layout, event)
    keys, levels = {}, {}
    for role in ("targets", "inputs", "auxiliaries"):
        for name in rows[0][role]:
            data = [r[role][name] for r in rows]
            flat = np.concatenate(data).astype(float)
            if not np.isfinite(flat).all():
                raise ValueError("Nonfinite fitting signal")
            base = float(np.mean(flat))
            scale = float(np.std(flat))
            if np.ptp(flat) == 0:
                if role != "auxiliaries":
                    raise ValueError("Constant target or unexcited external input")
                continue
            levels[name] = [base, scale]
            keys[name] = content_hash(data)
    if len(set(keys.values())) != len(keys):
        raise ValueError("Identical signals leave assignment unresolved")
    drivers = sorted(layout["inputs"], key=keys.get)
    aux = sorted((k for k in layout["auxiliaries"] if k in keys), key=keys.get)
    if not (1 <= len(drivers) <= 5 and len(aux) <= 4):
        raise ValueError("Outside the current port assignment budget")
    return {
        "target": target,
        "levels": levels,
        "drivers": drivers,
        "aux": aux,
        "layout": layout,
        "duration": float(np.median([e["time"][-1] - e["time"][0] for e in events])),
    }


def series(d: dict, name: str, x) -> np.ndarray:
    shift, scale = d["levels"][name]
    return (np.asarray(x, dtype=float) - shift) / scale


def arrays(d: dict, e: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Signals are ordered by training content. No fitted output is a driver."""
    validate(d["layout"], e)
    h = np.diff(e["time"]) / d["duration"]
    signals = e["inputs"] | e["auxiliaries"]
    y = d["target"]
    u = np.column_stack([series(d, k, signals[k]) for k in d["drivers"] + d["aux"]])
    return h, u, float(series(d, y, e["initial"][y]))


@dataclass(frozen=True)
class Graph:
    """External input indices at each port and two optional measured quantities."""

    supply: tuple[int, ...]
    production: tuple[int, ...]
    exchange: tuple[int, ...]
    x: int | None
    q: int | None
    law: str
    shifted: bool = False

    def record(self) -> dict:
        return {
            k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()
        }

    @classmethod
    def restore(cls, row: dict) -> Graph:
        return cls(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}
        )

    def weights(self) -> list[str]:
        """Independent amplitudes. For measured exchange only total damping is known."""
        names = ["bias", "outflow", *(f"drive{i}" for i in self.supply)]
        if self.x is not None:
            names += ["source_scale"]
            if self.law != "linear":
                names += ["source_offset"]
        else:
            names += ["source_start", *(f"source{i}" for i in self.production)]
            if self.law != "linear":
                names += ["renewal"]
        if self.q is None:
            names += [
                "exchange_start",
                "coupling",
                *(f"exchange{i}" for i in self.exchange),
            ]
        else:
            names += ["exchange_scale"]
        return names

    def nonlinear(self) -> list[str]:
        rates = []
        if self.q is None:
            rates.append("exchange_rate")
        if self.x is None:
            rates.append("source_rate")
        if self.law == "depletion":
            rates.append("feedback_rate")
        if self.law != "linear":
            rates.append("slope")
            if self.shifted:
                rates.append("shift")
        return rates

    def parameters(self):
        return self.nonlinear() + self.weights()

    def cost(self) -> int:
        return len(self.parameters()) + 2 * (int(self.x is None) + int(self.q is None))


def graphs(d: dict) -> list[Graph]:
    """Try single-port allocations, then an overlapping allocation per binding.

    A measured quantity supplies that port directly. Inputs can act at
    multiple ports in the dense alternative. All varying input channels
    receive a prospective path. No unobserved index is inferred from a name.
    """
    drivers = tuple(range(len(d["drivers"])))
    aux = list(range(len(drivers), len(drivers) + len(d["aux"])))
    choices = []
    for x, q in product([*aux, None], repeat=2):
        if x is not None and x == q:
            continue
        active = [0] + ([1] if x is None else []) + ([2] if q is None else [])
        splits = []
        for assignment in product(active, repeat=len(drivers)):
            if 0 not in assignment:
                continue
            split = tuple(
                tuple(i for i, p in enumerate(assignment) if p == j) for j in range(3)
            )
            splits.append(split)
        dense = tuple(drivers if j in active else () for j in range(3))
        if dense not in splits:
            splits.append(dense)
        for direct, prod, exch in splits:
            if x is None and not prod:
                # A memory driven only by the output can still change production.
                laws = ["depletion"]
            elif x is not None:
                laws = ["linear", "modulated"]
            else:
                laws = ["linear", "modulated", "depletion"]
            choices.extend(Graph(direct, prod, exch, x, q, law) for law in laws)
    return choices


def gain(y, slope, shift=0.0):
    """Smooth positive rate ratio with bounded amplification for any state value."""
    return np.exp(4.0 * (np.tanh(0.25 * slope * y + shift) - np.tanh(shift)))


def initial(g: Graph, p: dict, y: float) -> np.ndarray:
    return np.array([y, p.get("source_start", 0.0), p.get("exchange_start", 0.0)])


def rhs(g: Graph, p: dict, s: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Plain NumPy model, independent of the projection and fit integrator."""
    y, x, q = s
    k = gain(y, p.get("slope", 0.0), p.get("shift", 0.0))
    dx = dq = 0.0
    if g.x is None:
        dx = (
            p.get("renewal", 0.0)
            + sum(p[f"source{i}"] * u[i] for i in g.production)
            - (p["source_rate"] + p.get("feedback_rate", 0.0) * k) * x
        )
    else:
        x = p.get("source_offset", 0.0) + p["source_scale"] * u[g.x]
    if g.q is None:
        exchange = q - p["coupling"] * y
        dq = p["exchange_rate"] * (
            sum(p[f"exchange{i}"] * u[i] for i in g.exchange) - exchange
        )
    else:
        # With measured q, outflow is the sum of both linear damping terms.
        exchange = p["exchange_scale"] * u[g.q]
    dy = p["bias"] + sum(p[f"drive{i}"] * u[i] for i in g.supply) - p["outflow"] * y
    return np.asarray([dy + exchange + k * x, dx, dq])
