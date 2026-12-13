"""Construct conservative equations for two threshold stores in series.

The language adapter recognizes explicit transfer directions and tagged survey
channels. The numerical search uses interval balances on training events only.
It assumes instantaneous transfer, no other losses, and a separate power law
in positive excess level for each outlet. These are hypotheses, not identities
deduced from the data. Unsupported layouts yield no candidates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.research.trajectory_function_fitting import _rows, validate_formula
from autoformalism.search.topology_compatibility import CompleteTrajectory


@dataclass(frozen=True)
class _Store:
    level: str
    inflow: str
    area: str
    threshold: str
    initial: str


def _inventory(prompt: str, row: CompleteTrajectory) -> tuple[_Store, ...]:
    """Bind an explicit directed link to two disjoint sets of public channels."""
    words = " ".join(prompt.lower().split())
    links = set(re.findall(r"\bleaves (\w+) enters (\w+)\b", words))
    links.update(re.findall(r"\btransfer from (\w+) to (\w+)\b", words))
    if (
        len(links) != 1
        or not all(
            w in words for w in ("threshold", "transfer", "linearly interpolated")
        )
        or not re.search(r"\b(?:discharge|outlet)\b", words)
        or re.search(r"\b(?:no|without) (?:internal |volumetric )*transfer\b", words)
        or len(row.targets) != 1
        or len(row.inputs) != 2
        or row.auxiliaries
    ):
        return ()
    source, sink = links.pop()
    aliases = {"upstream": "up", "downstream": "down"}
    target = next(iter(row.targets))
    stem, _, suffix = target.rpartition("_")
    if not stem or suffix.lower() not in {sink, aliases.get(sink)}:
        return ()
    declared = set(re.findall(r"`([a-zA-Z]\w*)`", prompt))
    if target not in declared:
        return ()

    def names(role: str, group: dict, roots: set[str]) -> list[str]:
        return [
            key
            for key in group
            if key in declared
            and key.lower().partition("_")[0] in roots
            and key.lower().partition("_")[2] in {role, aliases.get(role)}
        ]

    stores = []
    for role in (source, sink):
        rates = names(role, row.inputs, {"inflow", "runoff", "supply"})
        areas = names(role, row.covariates, {"area"})
        limits = names(role, row.covariates, {"threshold", "crest"})
        starts = (
            names(role, row.covariates, {"initial"}) if role == source else [target]
        )
        if any(len(matches) != 1 for matches in (rates, areas, limits, starts)):
            return ()
        level = stem + "_" + starts[0].split("_")[-1] if role == source else target
        stores.append(_Store(level, rates[0], areas[0], limits[0], starts[0]))
    if (
        stores[0].level in row.targets | row.inputs | row.covariates
        or stores[0].inflow == stores[1].inflow
    ):
        return ()
    return tuple(stores)


@dataclass(frozen=True)
class _Event:
    dt: np.ndarray
    supply: np.ndarray
    net_outflow: np.ndarray
    excess: np.ndarray
    source_volume: float
    source_area: float
    isolated: np.ndarray


def _event(row: CompleteTrajectory, source: _Store, sink: _Store) -> _Event:
    """Use available room above the initial level to certify zero transfer."""
    c = row.covariates
    dt = np.diff(row.time)
    if min(c[source.area], c[sink.area]) <= 0:
        raise ValueError("Expected positive storage areas")
    if min(c[source.threshold], c[sink.threshold], c[source.initial]) < 0:
        raise ValueError("Expected nonnegative initial level and thresholds")

    def volume(store: _Store) -> np.ndarray:
        u = np.asarray(row.inputs[store.inflow])
        if min(u) < 0:
            raise ValueError("Isolation requires nonnegative supplies")
        return dt * (u[1:] + u[:-1]) / 2

    supply = volume(source)
    initial = c[source.area] * (c[source.initial] - c[source.threshold])
    level = np.asarray(row.targets[sink.level])
    return _Event(
        dt,
        supply,
        volume(sink) - c[sink.area] * np.diff(level),
        level - c[sink.threshold],
        initial,
        c[source.area],
        np.cumsum(supply) <= -initial,
    )


def _mean(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    """Exact mean of positive excess to p for a linearly changing level."""
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    active = (hi > 0) & (hi > lo)
    result = np.maximum(hi, 0) ** p
    fraction = (hi[active] - lo[active]) / hi[active]
    integral = np.ones_like(fraction)
    above = fraction < 1
    integral[above] = -np.expm1((p + 1) * np.log1p(-fraction[above]))
    result[active] *= integral / ((p + 1) * fraction)
    return result


@dataclass(frozen=True)
class _Law:
    power: float
    gain: float
    error: float
    free: bool


def _laws(events: list[_Event], outlet: _Law | None = None) -> list[_Law]:
    """Profile nonnegative gains, conditionally reconstructing the hidden store."""
    samples = []
    for e in events:
        excess, volume, mask = e.excess, e.net_outflow, e.isolated
        if outlet is not None:
            loss = outlet.gain * _mean(excess[:-1], excess[1:], outlet.power)
            # Subtract the measured net outflow from the proposed external
            # loss. Keep signed residuals where the transfer is not known.
            volume = np.where(mask, 0, loss * e.dt - volume)
            change = np.r_[0, np.cumsum(e.supply - volume)]
            excess = (e.source_volume + change) / e.source_area
            mask = ~mask
        samples.append((excess[:-1][mask], excess[1:][mask], e.dt[mask], volume[mask]))
    a, b, dt, v = (np.concatenate(col) for col in zip(*samples, strict=True))
    if not np.any(np.maximum(a, b) > 0):
        return []

    def estimate(p: float, free: bool = False) -> _Law:
        x = _mean(a, b, p)
        gain = max(0.0, float((x @ v) / (x @ (x * dt))))
        error = float(np.sum((x * gain - v / dt) ** 2 * dt))
        return _Law(p, gain, error, free)

    fixed = [estimate(p) for p in (1.0, 1.25, 1.5, 1.75, 2.0)]
    spread = max(m.error for m in fixed) - min(m.error for m in fixed)
    if spread <= 1e-12 * (v @ (v / dt)):
        return []  # No evidence to distinguish powers.
    opt = minimize_scalar(lambda p: estimate(p).error, bounds=(1, 2), method="bounded")
    if opt.success:
        fixed.append(estimate(float(opt.x), free=True))
    return [law for law in fixed if law.gain > 0]


def _flux(store: _Store, law: _Law, parameters: dict) -> str:
    """Encode a nonnegative discharge in the restricted expression grammar."""
    gain, shape = f"gain_{store.level}", f"shape_{store.level}"
    parameters[gain] = law.gain
    h = f"max({store.level} - {store.threshold}, 0)"
    if law.free:
        parameters[shape] = float(np.log((law.power - 1) / (2 - law.power)))
        # The extra factor h keeps flow zero even where log is guarded.
        term = f"{h} * exp(sigmoid({shape}) * log(max({h}, 1e-12)))"
    elif law.power == 2:
        term = f"{h}**2"
    else:
        term = h
        quarters = int(4 * (law.power - 1))
        if quarters >= 2:
            term += f" * sqrt({h})"
        if quarters % 2:
            term += f" * sqrt(sqrt({h}))"
    return f"abs({gain}) * {term}"


def generate(prompt: str, rows: list[dict], limit: int) -> list[dict]:
    """Rank linked laws by duration-weighted RMS rate error across all intervals."""
    if limit < 1:
        raise ValueError("Expected a positive candidate limit")
    training = _rows(rows, "train")
    stores = _inventory(prompt, training[0])
    if not stores:
        return []
    return generate_pairs(stores, training, limit)


def generate_pairs(
    stores: tuple[_Store, _Store],
    training: list[CompleteTrajectory],
    limit: int | None = None,
) -> list[dict]:
    """Fit and rank pairs from already bound roles and training intervals."""
    if not training or any(not r.trajectory_id.startswith("train_") for r in training):
        raise ValueError("Expected training events for the interval balance screen")
    source, sink = stores
    events = [_event(row, source, sink) for row in training]
    duration = sum(float(e.dt.sum()) for e in events)
    pairs = [
        (inside, outside)
        for outside in _laws(events)
        for inside in _laws(events, outside)
    ]
    pairs.sort(key=lambda p: (p[0].error + p[1].error, p[0].free + p[1].free))

    def label(law: _Law) -> str:
        return "free" if law.free else str(law.power)

    isolated = sum(int(e.isolated.sum()) for e in events)
    candidates = []
    for inside, outside in pairs[:limit]:
        parameters = {}
        transfer = _flux(source, inside, parameters)
        discharge = _flux(sink, outside, parameters)
        equations = {
            source.level: f"({source.inflow} - {transfer}) / {source.area}",
            sink.level: f"({sink.inflow} + {transfer} - {discharge}) / {sink.area}",
        }
        graph = {
            "variable_types": {s.level: "differential" for s in stores},
            "sources": {
                y: sorted(
                    RestrictedParser().parse(rhs, location=y).symbols
                    - parameters.keys()
                )
                for y, rhs in equations.items()
            },
            "initializers": {
                s.level: {"mode": "observed_initial", "channel": s.initial}
                for s in stores
            },
        }
        formula = {"equations": equations, "parameters": parameters, "initializers": {}}
        candidates.append(
            {
                "family": f"threshold-transfer-{label(inside)}-outlet-{label(outside)}",
                "graph": graph,
                "formula": validate_formula(graph, formula),
                "evidence": {
                    "rule": "Opposite signs on shared flux before area conversion",
                    "ranking": "Isolated outlet then reconstructed transfer",
                    "transfer": [source.level, sink.level],
                    "external_outlet": sink.level,
                    "isolated_intervals": isolated,
                    "power_starts": [inside.power, outside.power],
                    "balance_rate_rmse": float(
                        np.sqrt((inside.error + outside.error) / duration)
                    ),
                    "screened_pairs": len(pairs),
                },
            }
        )
    return candidates
