"""Independently replay frozen proposal forecasts and bound two structural errors."""

from __future__ import annotations

import argparse
from math import exp
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts.run_public_cstr_discovery import PUBLIC, inputs, load_rows

DEFAULT = Path("output/cstr-20b-forecast-fits-v1")
LINEAR = {"linear_signed", "linear_positive"}
DYNAMIC = LINEAR | {"arrhenius_positive", "arrhenius_negative"}
INITIAL = "initial_arrhenius_positive"
VARIANTS = DYNAMIC | {INITIAL}


def replay(model: dict, time: list, initial: float, supplied: dict) -> np.ndarray:
    """Integrate the physical temperature equation on each knot interval."""
    variant = model["variant"]
    if variant not in VARIANTS:
        raise ValueError(f"Unknown fitted equation: {variant}")
    p = model["coefficients"]
    a, b, h = (p[k] for k in ("feed", "jacket", "heat_at_reference"))
    activation, ref = p["activation_temperature"], p["reference_temperature"]
    t = np.asarray(time, dtype=float)
    signals = np.column_stack([supplied[k] for k in ("Tf", "Tj", "C")])
    if (
        t.ndim != 1
        or len(t) < 2
        or len(t) != len(signals)
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(signals).all()
        or not np.isfinite([a, b, h, activation, ref, initial]).all()
        or ref <= 0
        or initial <= 0
    ):
        raise ValueError("Invalid application of physical temperature equation")

    def rate(y: float, x: np.ndarray) -> float:
        if y <= 0:
            raise ValueError("Absolute reactor temperature crossed zero")
        tf, tj, concentration = x
        # h multiplies C at ref. The expression corresponds to k0*exp(-Ea/RT).
        response = exp(activation * (1 / ref - 1 / y)) if variant not in LINEAR else 1.0
        return a * (tf - y) + b * (tj - y) + h * response * concentration

    if variant == INITIAL:
        return initial + (t - t[0]) * rate(initial, signals[0])
    curve = np.empty_like(t)
    curve[0] = initial
    for i, dt in enumerate(np.diff(t)):
        first, slope = signals[i], (signals[i + 1] - signals[i]) / dt

        def rhs(s, y, first=first, slope=slope):
            return [rate(float(y[0]), first + s * slope)]

        result = solve_ivp(
            rhs, (0, dt), [curve[i]], method="DOP853", rtol=1e-11, atol=1e-11
        )
        if not result.success:
            raise ArithmeticError(result.message)
        curve[i + 1] = result.y[0, -1]
    return curve


def error_floors(event: dict, observed: list, scale: float) -> dict:
    """Give an optimistic error bound for constant-slope and cooling-only equations."""
    t = np.asarray(event["time"], dtype=float)
    y = np.asarray(observed, dtype=float)
    x = t - t[0]
    y0 = float(event["initial"])
    u = event["supplied"]
    if (
        len(x) < 2
        or y.shape != x.shape
        or not np.isfinite(y).all()
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(scale)
        or scale <= 0
        or y[0] != y0
        or np.any(np.asarray(u["C"]) < 0)
    ):
        raise ValueError("Bounds require aligned nonnegative concentration and true T0")
    # Even separate unrestricted slopes cannot outperform the best line through T0.
    slope = float((x @ (y - y0)) / (x @ x))
    line_error = y - (y0 + slope * x)
    # No earlier interior maximum is missed under piecewise-linear interpolation.
    highest_surrounding = np.maximum.accumulate(np.maximum(u["Tf"], u["Tj"]))
    upper = np.maximum(y0, highest_surrounding)
    delta = np.maximum(0.0, y - upper)

    def errors(diff: np.ndarray) -> dict:
        mse = float(diff @ diff / len(diff))
        return {"rmse_floor_K": mse**0.5, "nmse_floor": mse / scale**2}

    peak = int(np.argmax(delta))
    return {
        INITIAL: errors(line_error) | {"unrestricted_event_slope": slope},
        "arrhenius_negative": errors(delta)
        | {
            "peak_violation_K": float(delta[peak]),
            "time": float(t[peak]),
            "observation_K": float(y[peak]),
            "upper_bound_K": float(upper[peak]),
        },
    }


def shared_initial_bound(rows: dict, scale: float) -> dict:
    """Allow one arbitrary slope per distinct quartet of observed initial values."""
    groups = {}
    for key, row in rows.items():
        y = np.asarray(row["targets"]["T"])
        t = np.asarray(row["time"]) - row["time"][0]
        initials = (float(y[0]), *(row["supplied"][k][0] for k in ("Tf", "Tj", "C")))
        groups.setdefault(initials, []).append((key, t, y - y[0]))
    details, nmse = [], {}
    for initials, events in groups.items():
        # Equal event weights, including when the lengths of the grids differ.
        q = sum((t @ y) / len(t) for _, t, y in events)
        norm = sum((t @ t) / len(t) for _, t, _ in events)
        slope = float(q / norm)
        for name, t, y in events:
            nmse[name] = float(np.mean(((y - slope * t) / scale) ** 2))
        details.append(
            {
                "initials_T_Tf_Tj_C": list(initials),
                "events": sorted(e for e, _, _ in events),
                "oracle_slope": slope,
            }
        )
    return {
        "groups": details,
        "mean_nmse_floor": float(np.mean(list(nmse.values()))),
        "method": "Post-scoring lower bound using identical observed initial inputs"
        " and unrestricted per-group slopes. Never used in forecasts.",
    }


def audit(root: Path, packet: Path) -> dict:
    """Recompute validation scores and save reproducible per-event error bounds."""
    frozen = sealed_read(root / "frozen.json")
    forecasts = sealed_read(root / "forecasts.json")
    evaluated = sealed_read(root / "evaluation.json")
    if (
        forecasts["frozen"] != frozen["artifact_sha256"]
        or evaluated["forecasts"] != forecasts["artifact_sha256"]
    ):
        raise ValueError("Forecast and evaluation receipts refer to different models")
    models = frozen["models"]
    panel = evaluated["panels"]["validation"]
    rows = load_rows(packet, "val")
    if (
        set(models) != VARIANTS
        or set(rows) != set(panel)
        or set(rows) != set(forecasts["forecasts"])
    ):
        raise ValueError("An equation or validation event is missing")
    scale = frozen["scale_K"]
    max_delta = {}
    max_score_delta = {}
    floors = {}
    events = {}
    for eid, row in rows.items():
        event = inputs(row, "T")
        original = forecasts["forecasts"][eid]
        data = panel[eid]
        y = row["targets"]["T"]
        if data["observed"] != y or original["time"] != event["time"]:
            raise ValueError(f"{eid}: frozen and public observations differ")
        floors[eid] = error_floors(event, y, scale)
        events[eid] = {}
        for key, model in models.items():
            if key in original["errors"]:
                events[eid][key] = {"error": original["errors"][key]}
                continue
            raw = original["predictions"][key]
            if raw != data["predictions"][key]:
                raise ValueError("Scored forecast differs from the sealed forecast")
            pred = np.asarray(raw)
            replayed = replay(model, **event)
            if len(replayed) != len(pred) or not np.isfinite(replayed).all():
                raise ValueError("Incomplete independent rollout")
            delta = float(np.max(np.abs(pred - replayed)))
            rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
            nmse = (rmse / scale) ** 2
            if not np.isclose(
                nmse, data["scores"][key]["nmse"], rtol=1e-12, atol=1e-16
            ):
                raise ValueError("Score differs from direct validation recomputation")
            independent_nmse = float(np.mean(((replayed - y) / scale) ** 2))
            max_score_delta[key] = max(
                max_score_delta.get(key, 0), abs(nmse - independent_nmse)
            )
            floor = floors[eid].get(key)
            if floor and rmse + delta + 1e-8 < floor["rmse_floor_K"]:
                raise ValueError(f"{eid} violates {key} mathematical RMSE floor")
            events[eid][key] = {
                "dop853_or_exact_nmse": independent_nmse,
                "max_abs_difference_K": delta,
                "rmse_K": rmse,
                "nmse": nmse,
            }
            max_delta[key] = max(max_delta.get(key, 0), delta)

    sealed_write(
        root / "shared-initial-bound.json",
        {
            "evaluation": evaluated["artifact_sha256"],
            **shared_initial_bound(rows, scale),
        },
    )
    return sealed_write(
        root / "audit.json",
        {
            "evaluation": evaluated["artifact_sha256"],
            "method": "DOP853 per public input interval or exact straight line",
            "scale_K": scale,
            "max_abs_difference_K": max_delta,
            "max_absolute_nmse_difference": max_score_delta,
            "events": events,
            "event_error_floors": floors,
            "mean_nmse_floors": {
                key: float(np.mean([f[key]["nmse_floor"] for f in floors.values()]))
                for key in (INITIAL, "arrhenius_negative")
            },
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--public", type=Path, default=PUBLIC)
    args = parser.parse_args()
    result = audit(args.root, args.public)
    print("Maximum rollout differences (K)", result["max_abs_difference_K"])
    print("Model-independent parameter bounds on NMSE", result["mean_nmse_floors"])


if __name__ == "__main__":
    main()
