"""A finite process vocabulary for introducing a distinguishing history.

Each proposal crosses a proven information cut. The old sign restrictions,
tied flows, widths, preparations and any fitted scalar correction travel by
index. Only the downstream gain of a new dynamic route starts at zero.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import chain, combinations

import numpy as np

from scripts.feedback_paths import fit, graph
from scripts.graph_release import locks
from scripts.robust_transfer import models
from scripts.robust_transfer.surgery import Seed

from . import ports

Flow = graph.Flow


@dataclass(frozen=True)
class Blueprint:
    """The first terms form a relay. The remaining gains are its readouts."""

    port: ports.Port
    mode: str
    relay: tuple[Flow, ...]
    readouts: tuple[Flow, ...]
    rate: float = 0.0
    start: float = 0.0
    width: float = 1.0
    center: float | None = None

    def feed_gains(self):
        if self.center is not None:
            return (self.rate, -2 * self.center * self.rate, self.rate)
        return (self.rate,) * len(self.relay)

    @property
    def extra(self) -> tuple:
        return self.relay + self.readouts

    @property
    def timing(self) -> str:
        return "memory" if self.relay else "existing"

    def metadata(self, index, drop):
        return asdict(self.port) | {
            "indices": list(range(index + len(self.relay), index + len(self.extra))),
            "drive_indices": list(range(index, index + len(self.relay))),
            "replaced": drop,
            "mode": self.mode,
            "timing": self.timing,
        }


def coordinate(value):
    """Ignore sub-ulp order variations in rate and shape *starts* only."""
    return float(format(value, ".12g"))


def rates(data):
    """One lag slower and one faster than the empirical movement scale."""
    dt = data.mesh.batch.delta
    cap = min(100.0, 6.0 / np.max(dt))
    return tuple(
        dict.fromkeys(
            coordinate(min(k * fit.rate(data), 0.9 * cap)) for k in (0.5, 2.0)
        )
    )


def generate(port, model, coords, speeds):
    """Use already-varying quantities. All state coordinates are simulated."""
    source, receiver = port.carrier, port.receiver
    drive = coords[source]
    width = coordinate(np.clip(np.sqrt(np.mean(drive**2)), 0.005, 50))

    # A free linear + squared term permits an unknown center even when no
    # signed range or stimulus baseline is specified. No empirical cutoff.
    def term(*factors, shape="level"):
        return Flow(("+" + receiver,), shape, tuple(factors), True)

    def offer(label, *terms):
        return Blueprint(port, label, (), terms, width=width)

    u = term(source)
    even = term(source, source)
    yield offer("linear", u)
    yield offer("power2", even)
    yield offer("power3", term(source, source, source))
    yield offer("quadratic", u, even)
    yield offer("cubic", u, even, term(source, source, source))
    for name in ("sat", "tanh", "hill", "log", "sin"):
        yield offer(name, term(source, shape=name))
    # Only interactions with a quantity already available at this port
    # or with its state. This does not assume a direct external arrow.
    partners = sorted(
        ({k for k, v in model.edges if v == receiver} | {receiver}) - {source}
    )
    for v in partners:
        yield offer("modulated", term(source, v))
        yield offer("affine_modulation", u, term(source, v))
        yield offer("quadratic_modulation", term(source, v), term(source, source, v))
    if len(model.hidden) >= 2:
        return
    z = f"z{len(model.hidden) + 1}"
    initial = coordinate(np.clip(np.median(drive), -10.0, 10.0))
    for speed in speeds:

        def lagged(label, power, *terms, rate=speed):
            feed = Flow(("+" + z,), "level", (source,) * power)
            drain = Flow(("-" + z,), "level", (z,))
            return Blueprint(
                port, label, (feed, drain), terms, rate, initial**power, width
            )

        h = term(z)
        h2 = term(z, z)
        yield lagged("relay", 1, h)
        yield lagged("power_then_relay", 2, h)
        if abs(initial) > 1e-7:
            base = lagged("center_then_relay", 2, h)
            extra = Flow(("+" + z,), "level", (source,), True)
            # u² - 2 c u is (u-c)² up to a constant absorbed by the old
            # intercept. These are independently fitted after initialization.
            yield Blueprint(
                port,
                base.mode,
                (base.relay[0], extra, base.relay[1]),
                (h,),
                speed,
                -(initial**2),
                width,
                initial,
            )
        yield lagged("relay_then_power", 1, h2)
        yield lagged("relay_then_quadratic", 1, h, h2)
        yield lagged("relay_then_hill", 1, term(z, shape="hill"))
        yield lagged("parallel", 1, h, u)
        yield lagged("lag_interaction", 1, h, term(z, source))
        yield lagged("quadratic_parallel", 1, h, h2, u, even)
        for v in partners:
            yield lagged("relay_modulated", 1, term(z, v))


def graph_for(old: graph.Model, proposal: Blueprint, drop: tuple[int, ...] = ()):
    """No split incidences, dummy states or implicit removal of required terms."""
    if any(not 0 <= i < len(old.flows) for i in drop) or len(drop) != len(set(drop)):
        raise ValueError("Unknown removal")
    hidden = old.hidden + (("signed",) if proposal.relay else ())
    kept = tuple(f for i, f in enumerate(old.flows) if i not in drop)
    cls = graph.Model if hidden else models.Observed
    return cls(hidden, kept + proposal.extra)


def eligible(problem, ev, base, proposal, drops, addition=None):
    """When at capacity replace at most two whole legal processes, never a state."""
    excess = max(
        0,
        len(base.flows)
        + len(proposal.extra)
        + int(addition is not None)
        - graph.MAX_FLOWS,
    )
    if excess > 2:
        return None, (), "capacity"
    cause = "no_legal_removal"
    for drop in combinations(drops, excess):
        m = graph_for(base, proposal, drop)
        try:
            m.validate(problem.data.brief)
            if not m.hidden:
                models.require_scope(problem.context)
        except ValueError as exc:
            cause = str(exc)
            continue
        if addition and any(
            (v["name"], addition["target"]) not in m.edges for v in addition["axes"]
        ):
            cause = "lost_function_driver"
            continue
        q = proposal.port
        if q.source not in ports.cone(m.edges, q.target):
            cause = "lost_carrier"
            continue
        if why := ports.veto(problem, ev, base.edges, m.edges):
            cause = why
            continue
        return m, drop, None
    return None, (), cause


def transport(t, seed: Seed, proposal: Blueprint, drop: tuple[int, ...]) -> Seed:
    """Carry every prior coefficient exactly by role instead of slicing a tail."""
    before = models.build(t.brief, seed.model, seed.addition)
    old = before.model
    keep = [j for j in range(len(old.flows)) if j not in drop]
    m = graph_for(old, proposal, drop)
    raw = locks.plain(asdict(m))
    f = models.build(t.brief, raw, seed.addition)
    p = models.allowed(t, before, seed.theta, seed.addition is not None)
    starts = [p[i] for i in before.initials.values()]
    if proposal.relay:
        starts.append(proposal.start)
    gains = [p[i] for i in keep]
    gains.extend(proposal.feed_gains())
    gains.extend([0.0] * len(proposal.readouts))
    widths = chain(
        (p[before.widths[i]] for i in keep if i in before.widths),
        (proposal.width for f1 in proposal.extra if f1.shape != "level"),
    )
    theta = [*gains, *widths, *starts] + ([p[-1]] if seed.addition else [])
    point = models.allowed(t, f, theta, seed.addition is not None)
    return Seed(raw, point.tolist(), seed.addition, proposal.metadata(len(keep), drop))


def filter_axis(coords, delta, reset, speed, initial):
    """First-order response to a linearly interpolated probe, just for ranking."""
    n = len(delta)
    a, b = coords[:n], coords[n:]
    k = speed * delta
    rem = np.exp(-k)
    mix = -np.expm1(-k) / k
    forcing = (mix - rem) * a + (1 - mix) * b
    left = np.empty(n)
    right = np.empty(n)
    value = float(initial)
    for j in range(n):
        if reset[j]:
            value = float(initial)
        left[j] = value
        value = rem[j] * value + forcing[j]
        right[j] = value
    return np.r_[left, right]
