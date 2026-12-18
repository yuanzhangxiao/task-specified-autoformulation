"""Try reducing a parallel input path under paired and level safeguards."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import fit_protection, response_shape
from autoformalism.research.training_route_refit import PER_TARGET

# Leave a small margin inside the caps for integration error on fine replay.
SEARCH_RESERVE = 0.001


def change_caps(reference: dict, scales: dict) -> dict:
    """All channels use the same MSE allowance, in physical units squared."""
    return {
        n: PER_TARGET * r["change_rmse"] ** 2
        + fit_protection.ROUND_OFF * scales[n] ** 2
        for n, r in reference["channels"].items()
    }


def shrink(
    engine, route: dict, protected: dict, metrics: dict, restricted: dict, parent: dict
):
    """Minimize the retained fraction of the upstream gain from a feasible fit.

    The caller separately replays the terminal against all original checks.
    Only the exposed and paired events are needed in this local search.
    """
    (pair,) = protected["response_shape"]["pairs"]
    params = protected["fit"]["parameters"]
    keys = [route[k] for k in ("upstream_gain", "immediate", "filtered", "log_rate")]
    if not params[keys[0]]:
        raise ValueError("Expected a nonzero upstream contribution")
    initial = np.array([params[k] for k in keys], dtype=float)
    units = np.maximum(np.abs(initial), 1.0)
    units[0] = initial[0]
    units[-1] = 1.0
    x0 = initial / units
    index = {r.trajectory_id: i for i, r in enumerate(engine.rows)}
    on, off = index[pair["on"]], index[pair["off"]]
    records = [engine.records[i] for i in (on, off)]
    focus = engine.names.index(pair["target"])
    actual, control = [
        np.array([engine.rows[i].targets[n] for n in engine.names]) for i in (on, off)
    ]
    start = pair["start"]
    signal = (actual - control)[:, start:]
    phases = response_shape._phases(signal[focus])
    peak = np.max(abs(signal[focus]))
    (base,) = restricted["response_shape"]["pairs"]
    phase_caps = [
        PER_TARGET * base["phase_errors"][k]["rmse"] ** 2 + fit_protection.ROUND_OFF
        for k in phases
    ]
    caps = [
        fit_protection.limits(r)["events"][pair["on"]] for r in (restricted, parent)
    ]
    event_caps = [
        min(row[k] for row in caps) + fit_protection.ROUND_OFF for k in engine.names
    ]
    delta_caps = change_caps(metrics, engine.scales)
    limits = np.array(
        [*phase_caps, *event_caps, *[delta_caps[k] for k in engine.names]]
    )
    calls = 0

    def unpack(x):
        return params | dict(zip(keys, (x * units).tolist(), strict=True))

    def slack(x):
        nonlocal calls
        calls += 1
        (y, _), (z, _) = engine.model.run(records, engine.vector(unpack(x)))
        errors = (y - z)[:, start:] - signal
        phase_mse = [
            np.mean((errors[focus, window] / peak) ** 2) for window in phases.values()
        ]
        event_mse = np.mean(((y - actual)[:, 1:] / engine.scale[:, None]) ** 2, axis=1)
        return (
            1
            - SEARCH_RESERVE
            - np.concatenate([phase_mse, event_mse, np.mean(errors**2, axis=1)])
            / limits
        )

    t = np.asarray([r.time for r in engine.rows])
    bounds = [
        (0.0, 1.0),
        (None, None),
        (None, None),
        (-np.log(np.median(t[:, -1] - t[:, 0])), -np.log(np.max(np.diff(t, axis=1)))),
    ]
    result = minimize(
        lambda x: x[0],
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints={"type": "ineq", "fun": slack},
        options={"ftol": 1e-9, "maxiter": 100},
    )
    return unpack(result.x), {
        "success": bool(result.success),
        "status": int(result.status),
        "iterations": int(result.nit),
        "calls": calls,
        "retained": float(result.x[0]),
        "terminal": (result.x * units).tolist(),
        "change_caps": delta_caps,
    }
