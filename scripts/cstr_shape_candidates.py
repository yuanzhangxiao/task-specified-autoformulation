"""Construct and fit public reactor-temperature balances on whole training events."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.signal import lfilter

from autoformalism.search.topology_compatibility import CompleteTrajectory
from scripts import bounded_rehearsal_cstr as base

CONTROL = base.CONTROL
STOCK = "stock_balance"
Stage = Literal["screen", "full"]


_CHANNEL_UNIT = re.compile(
    r"^\s*-\s+([A-Za-z_]\w*)\(t\)\s*:[^\n]*?\[unit:\s*([^\]\n]+)\]\s*$",
    re.MULTILINE,
)


def matched_stocks(spec: dict) -> list[tuple[str, str, str]]:
    """Pair supplied stocks and feeds having an unambiguous identical public unit."""
    units: dict[str, set[str]] = {}
    for name, unit in _CHANNEL_UNIT.findall(spec.get("public_prompt", "")):
        units.setdefault(name, set()).add(" ".join(unit.split()))
    pairs = []
    for stock in sorted(set(spec["auxiliaries"])):
        if len(units.get(stock, ())) != 1:
            continue
        for feed in sorted(set(spec["external_inputs"])):
            if stock != feed and units.get(stock) == units.get(feed):
                pairs.append((stock, feed, next(iter(units[stock]))))
    return pairs


def inventory(spec: dict | None = None) -> dict[str, dict]:
    """Register inherited heat laws and a supplied-stock heat reconstruction."""
    if spec is None:
        spec = base.thermal._read(
            base.reactor.PUBLIC, base.thermal.EASY, "specification"
        )
    if (
        spec["targets"] != ["T"]
        or "Tf" not in spec["external_inputs"]
        or "Tj" not in spec["auxiliaries"]
    ):
        raise ValueError("Need measured T and supplied feed Tf and jacket Tj")
    forms = {}
    powers = base.reactor.SCREEN_POWERS if "C" in spec["auxiliaries"] else ()
    for p in powers:
        for law in base.continuation.FAMILIES:
            thermal = law != "concentration"
            heat = f"c C^{p:g}"
            if thermal:
                heat += " exp[β (1/Tmin - 1/T)/(1/Tmin - 1/Tmax)]"
            forms[base._key(law, p)] = {
                "law": law,
                "power": p,
                "complexity": 3 + int(thermal) + int(p != 1),
                "equation": f"T' = a(Tf - T) + b(Tj - T) + {heat}",
                "hypothesis": f"Reaction heat scales as C^{p:g}"
                + (" with temperature-sensitive gain." if thermal else "."),
            }
    for stock, feed, unit in matched_stocks(spec):
        forms[f"{STOCK}__{stock}__{feed}"] = {
            "law": STOCK,
            "stock": stock,
            "feed": feed,
            "unit": unit,
            "power": None,
            "complexity": 4,
            "equation": (
                f"Z(0) = T(0) + k {stock}(0); T = Z - k {stock}; "
                f"Z' = a(Tf - T) + b(Tj - T) + c({feed} - {stock})"
            ),
            "hypothesis": (
                f"Net depletion of {stock}, after accounting for transport "
                f"from {feed}, measures reaction heat up to a shared gain. "
                "Z is a temperature-equivalent balance."
            ),
        }
    return forms


def budget(stage: Stage) -> dict:
    """Specify a common upper evaluation allowance for every family per stage."""
    if stage not in {"screen", "full"}:
        raise ValueError("Expected screen or full fit")
    return {
        "window_partitions": [15, 1],
        "optimizer_starts": 2,
        "max_nfev_per_stage": 4 if stage == "screen" else 24,
    }


def inputs(row: CompleteTrajectory) -> dict:
    """Expose only initial target temperature, time and supplied forcing."""
    if set(row.inputs) & set(row.auxiliaries):
        raise ValueError("An external input also appears as an auxiliary")
    channels = dict(row.inputs) | dict(row.auxiliaries)
    if set(channels) & ({"time", "T0"} | set(row.targets)):
        raise ValueError("A supplied forcing collides with a target or reserved field")
    return {
        "time": list(row.time),
        "T0": row.targets["T"][0],
        **{k: list(values) for k, values in channels.items()},
    }


def _stock_data(x: dict, binding: dict) -> tuple:
    keys = ("time", "Tf", "Tj", binding["stock"], binding["feed"])
    if not (set(keys) | {"T0"}) <= set(x):
        raise ValueError("Missing required stock-balance forcing")
    t, feed, jacket, stock, inlet = (np.asarray(x[k], dtype=float) for k in keys)
    t0 = float(x["T0"])
    if (
        t.ndim != 1
        or len(t) < 2
        or any(s.shape != t.shape for s in (feed, jacket, stock, inlet))
        or not np.isfinite([t, feed, jacket, stock, inlet]).all()
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(t0)
        or min(t0, feed.min(), jacket.min()) <= 0
        or (binding["unit"] == "K" and min(stock.min(), inlet.min()) <= 0)
        or (
            "concentration" in binding["unit"].lower()
            and min(stock.min(), inlet.min()) < 0
        )
    ):
        raise ValueError(
            "Require finite physical signals on a strictly increasing grid"
        )
    return np.diff(t), t0, feed, jacket, stock, inlet


def _stock_curve(data: tuple, v: np.ndarray) -> np.ndarray:
    """Propagate the linear Z equation exactly between piecewise-linear input knots."""
    dt, t0, feed, jacket, stock, inlet = data
    a, b, c, k = v
    rate = a + b
    # Work relative to Z(0) for precision at large absolute temperatures.
    equilibrium = (
        a * (feed - t0) + b * (jacket - t0) + c * (inlet - stock)
    ) / rate + k * (stock - stock[0])
    h = rate * dt
    blend = -np.expm1(-h)
    ramp = np.where(h < 1e-5, h * (0.5 - h / 6), 1.0 - blend / h)
    forcing = blend * equilibrium[:-1] + ramp * np.diff(equilibrium)
    decay = np.exp(-h)
    if np.allclose(dt, dt[0], rtol=1e-12, atol=0):
        increments = lfilter([1], [1, -decay[0]], forcing)
    else:
        increments = np.empty_like(dt)
        level = 0.0
        for i, (weight, u) in enumerate(zip(decay, forcing, strict=True)):
            level = weight * level + u
            increments[i] = level
    return t0 + np.r_[0.0, increments] - k * (stock - stock[0])


def _min_heat(data: tuple, v: np.ndarray) -> float:
    """Check both endpoints of each linear reaction-heat segment."""
    dt, _, _, _, stock, inlet = data
    c, k = v[2:]
    available = inlet - stock
    return float(
        np.min(c * np.minimum(available[:-1], available[1:]) - k * np.diff(stock) / dt)
    )


def forecast(model: dict, x: dict) -> dict:
    """Roll the original equation from T0, checking the physical forecast domain."""
    allowed = {"time", "T0", *model["supplied_channels"]}
    if not set(x) <= allowed:
        raise ValueError("Unknown channel or future target supplied as forcing")
    if model["law"] != STOCK:
        keys = ("time", "T0", "Tf", "Tj", "C")
        if not set(keys) <= set(x):
            raise ValueError("Missing required kinetic forcing")
        return base.forecast(model, {k: x[k] for k in keys})
    data = _stock_data(x, model)
    v = np.asarray([model["best"][k] for k in ("a", "b", "c", "k")])
    if not np.isfinite(v).all() or min(v) <= base.reactor.COEFFICIENT_FLOOR:
        raise ValueError("Require positive finite exchange and consumption gains")
    if _min_heat(data, v) < -1e-9:
        raise ValueError("Supplied stock balance would imply negative reaction heat")
    curve = _stock_curve(data, v)
    if not np.isfinite(curve).all() or curve.min() <= 0:
        raise ValueError("Temperature left its positive finite domain")
    return {"T": curve.tolist()}


def _stock_fit(rows: list[CompleteTrajectory], stage: Stage, binding: dict) -> dict:
    """Use integrated increments for initialization, then fit full autonomous curves."""
    batches = [_stock_data(inputs(r), binding) for r in rows]
    truth = [np.asarray(r.targets["T"]) for r in rows]
    scale = float(np.std(np.concatenate(truth)))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("The training cohort has no temperature variation")
    matrices, responses = [], []
    for data, target in zip(batches, truth, strict=True):
        dt, _, feed, jacket, stock, inlet = data
        sources = np.column_stack((feed - target, jacket - target, inlet - stock))
        integral = 0.5 * dt[:, None] * (sources[:-1] + sources[1:])
        matrices.append(
            np.column_stack((integral, -np.diff(stock))) / np.sqrt(dt[:, None])
        )
        responses.append(np.diff(target) / np.sqrt(dt))
    x, y = np.concatenate(matrices), np.concatenate(responses)
    norms = np.maximum(np.linalg.norm(x, axis=0), 1e-10)
    weak = nnls(x / norms, y)[0] / norms
    lower = np.full(4, 1e-7)
    # Keep the incumbent heat fit's exchange bounds. The two stock gains have
    # no upper bound; their magnitudes depend on the matched public stock unit.
    upper = np.asarray([*base.continuation.UPPER[:2], np.inf, np.inf])
    start = np.clip(weak, 10 * lower, upper * (1 - 1e-7))
    design = budget(stage)
    best_mse, best_v = np.inf, None
    stages = []
    for start_id, initial in enumerate((start, np.maximum(0.5 * start, 10 * lower))):
        calls = 0

        def residual(v):
            nonlocal best_mse, best_v, calls
            calls += 1
            curves = [_stock_curve(data, v) for data in batches]
            err = np.concatenate(
                [(a - b) / scale for a, b in zip(curves, truth, strict=True)]
            )
            mse = float(np.mean(err**2))
            if (
                mse < best_mse
                and all(np.min(c) > 0 for c in curves)
                and all(_min_heat(d, v) >= -1e-9 for d in batches)
            ):
                best_mse, best_v = mse, v.copy()
            return err

        result = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            x_scale="jac",
            max_nfev=len(design["window_partitions"]) * design["max_nfev_per_stage"],
        )
        stages.append(
            {
                "start": start_id,
                "nfev": result.nfev,
                "residual_calls_including_finite_differences": calls,
                "status": result.status,
            }
        )
    if best_v is None:
        return {"valid": False, "model": None, "events": {}, "optimizer_stages": stages}
    model = {
        **binding,
        "scale_K": scale,
        "best": dict(zip(("a", "b", "c", "k"), best_v.tolist(), strict=True)),
    }
    events = {
        row.trajectory_id: base.score(
            model, base._observed(row), forecast(model, inputs(row))
        )["nmse"]
        for row in rows
    }
    return {"valid": True, "model": model, "events": events, "optimizer_stages": stages}


def fit(
    rows: list[CompleteTrajectory],
    family_id: str,
    stage: Stage = "full",
    *,
    spec: dict | None = None,
) -> dict:
    """Fit one registered family on identified public training events only."""
    if not rows or any(not r.trajectory_id.startswith("train_") for r in rows):
        raise ValueError("Fit requires exclusively public training events")
    if len({r.trajectory_id for r in rows}) != len(rows):
        raise ValueError("Repeated training event")
    design = budget(stage)
    forms = inventory(spec)
    if family_id not in forms:
        raise ValueError("Unregistered heat law or missing public forcing")
    form = forms[family_id]
    channels = sorted(set(rows[0].inputs) | set(rows[0].auxiliaries))
    if any(set(r.inputs) | set(r.auxiliaries) != set(channels) for r in rows):
        raise ValueError("Training rows must use the same public channels")
    if form["law"] == STOCK:
        if (
            form["stock"] not in rows[0].auxiliaries
            or form["feed"] not in rows[0].inputs
        ):
            raise ValueError("Missing declared stock or its feed")
        binding = {k: form[k] for k in ("law", "stock", "feed", "unit")}
        return _stock_fit(rows, stage, {**binding, "supplied_channels": channels})
    result = base._fit(rows, form["law"], form["power"], design)
    if result["valid"]:
        result["model"]["supplied_channels"] = channels
    return result
