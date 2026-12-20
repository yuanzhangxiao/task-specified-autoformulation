"""Probe stored models using input-only requests and synthetic waveforms."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.orion_cycles import model as cycles
from scripts.orion_cycles import oscillator as cycle
from scripts.orion_cycles.shoot import Shooting as CycleSimulation
from scripts.orion_feedback.data import Event, event, normalize
from scripts.orion_stability import model as stability
from scripts.orion_stability import oscillator as cubic
from scripts.orion_stability.shoot import Shooting as CubicSimulation

from .geometry import decompose


def _design(requests: list[dict], model: dict) -> list[Event]:
    """Retain only time grids, command inputs and measured starts."""
    if len(requests) < 2:
        raise ValueError("Need at least two fitting waveforms")
    rows = [
        normalize(
            model["scales"], event(row, model["input"], model["target"], training=False)
        )
        for row in requests
    ]
    return sorted(rows, key=lambda r: (tuple(r.t), tuple(r.u), float(r.y[0])))


def probes(rows: list[Event]) -> dict[str, Event]:
    """Preserve one common duration and one start across the whole synthetic bank."""
    t = np.linspace(
        0.0,
        np.median([r.t[-1] for r in rows]),
        max(9, int(np.median([len(r.t) for r in rows]))),
    )
    y = np.array([np.median([r.y[0] for r in rows])])
    out = {}
    for name, end in [("held", len(t)), ("pulse", round(3 * (len(t) - 1) / 8) + 1)]:
        for level in (-1.0, -0.5, 0.5, 1.0):
            u = np.zeros_like(t)
            u[round((len(t) - 1) / 4) + 1 : end] = level
            out[f"{name}_{level:+.1f}"] = Event(t, u, y)
    return out


def _simulate(model: dict, rows: list[Event], factor: int):
    """Free shooting. Output buffers repeat only the initial value."""
    rules = {
        cycles.VERSION: (cycles, cycle, CycleSimulation),
        stability.VERSION: (stability, cubic, CubicSimulation),
    }
    if model.get("protocol") not in rules:
        raise ValueError("Unsupported feedback estimator")
    api, osc, implementation = rules[model["protocol"]]
    if (
        model.get("artifact_sha256")
        != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"})
        or model["equations"] != api.equations()
        or model["route"] != "stable"
    ):
        raise ValueError("Expected a sealed primary model")
    p = np.asarray([model["parameters"][key] for key in osc.NAMES])
    if not np.all((p >= osc.LOW) & (p <= osc.HIGH)):
        raise ValueError("Invalid fitted point")
    s, t = model["orientation"]
    if s not in (-1, 1) or t not in (-1, 1):
        raise ValueError("Invalid orientation")
    data = [Event(e.t, e.u * s, np.full_like(e.t, t * e.y[0])) for e in rows]
    sim = implementation(data, factor)
    if sim.signals[:, 7].any():
        raise ValueError("Expected unforced shooting")
    y, j = sim.evaluate(p)
    widths = osc.HIGH - osc.LOW
    full = np.ones(len(p), dtype=bool)
    if model["structure"]["contrast"]["decay"] is not None:
        full[osc.NAMES.index("output_rate")] = False
    active = set(model["optimizer"]["active"])
    face = full & (p - osc.LOW > 1e-7 * widths) & (osc.HIGH - p > 1e-7 * widths)
    face &= np.asarray([k not in active for k in osc.NAMES])
    splits = np.cumsum([len(e.t) - 1 for e in data[:-1]])
    return (
        np.split(t * y, splits),
        np.split(t * j * widths, splits),
        {"open": full, "face": face},
    )


def _diagnose(values, fit_count: int, labels: list[str]):
    _, jac, sets = values
    records = {}
    for mode, mask in sets.items():
        blocks = [j[:, mask] for j in jac]
        geom = decompose(blocks[:fit_count])
        baseline = [geom.measure(j) for j in blocks[:fit_count]]
        checks = {
            k: geom.measure(j) for k, j in zip(labels, blocks[fit_count:], strict=True)
        }
        records[mode] = {
            "geometry": geom.summarize(),
            "training": baseline,
            "probes": checks,
        }
    return records


def _rms(x):
    return float(np.sqrt(np.mean(x * x)))


def audit(first: dict, second: dict, requests: list[dict], *, factor: int = 2) -> dict:
    """Evaluate two sealed primary laws on the same designs without any fitting."""
    if any(first[key] != second[key] for key in ("input", "target", "scales")):
        raise ValueError("Incompatible designs or target units")
    if factor not in (2, 4):
        raise ValueError("Use the registered grids")
    data = _design(requests, first)
    tests = probes(data)
    fits = [
        _simulate(model, [*data, *tests.values()], factor) for model in (first, second)
    ]
    gaps = [_rms(x - y) for x, y in zip(fits[0][0], fits[1][0], strict=True)]
    n = len(data)
    reference = max(gaps[:n])
    if not math.isfinite(reference):
        raise ValueError("Nonfinite disagreement")
    return {
        "grids": factor,
        "count": n,
        "envelope": math.sqrt(n),
        "families": {
            name: _diagnose(item, n, list(tests))
            for name, item in zip(("first", "second"), fits, strict=True)
        },
        "disagreement": {
            "training_max": reference,
            "training": gaps[:n],
            "probes": {
                k: {"rms": gap, "outside": bool(gap > reference)}
                for k, gap in zip(tests, gaps[n:], strict=True)
            },
        },
    }
