"""Independent synthetic controls for revisions of delayed input responses.

Only two measured outputs and the piecewise-linear drive leave the simulator.
The audit schedules have a separate entry point and are never simulated while
building a training case. All cases share a public contract and schedules.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.integrate import solve_ivp

_END = 44
_Knots = tuple[tuple[int, float], ...]
_Schedule = tuple[float, _Knots]

# Each preparation produces one unforced control and one intervention.
# The knots include the zero samples at the ends of each ramp.
_TRAIN = (
    (1.0, ((3, 0.0), (4, 0.25), (15, 0.25), (16, 0.0))),
    (1.6, ((8, 0.0), (13, 0.75), (18, 0.0))),
    (2.4, ((5, 0.0), (7, 1.1), (10, 1.1), (14, 0.0))),
)
_AUDIT = (
    (1.3, ((7, 0.0), (10, 0.48), (21, 0.48), (22, 0.0))),
    (2.1, ((2, 0.0), (4, 0.9), (7, 0.0), (12, 0.0), (13, 0.37), (19, 0.0))),
)


def cases() -> list[str]:
    """Return one in-family control and three model discrepancies."""
    return ["linear", "cascade", "cooperative", "saturating"]


def _contract() -> dict:
    """Expose the required route without identifying the simulated response."""
    targets = ["source", "receiver"]
    return {
        "mode": "system",
        "targets": targets,
        "target_domains": dict.fromkeys(targets, "nonnegative"),
        "external_inputs": ["drive"],
        "required_inputs": ["drive"],
        "directions": [],
        "units": dict.fromkeys([*targets, "drive"], "dimensionless"),
        "auxiliaries": [],
        "requirements": [
            {"id": "activation", "text": "The drive changes the source."},
            {"id": "transit", "text": "The source acts on the receiver after a delay."},
        ],
        "required_paths": [
            {
                "kind": "path",
                "requirement_id": "activation",
                "source": "drive",
                "target": "source",
            },
            {
                "kind": "delayed_path",
                "requirement_id": "transit",
                "source": "source",
                "target": "receiver",
            },
        ],
        "initialization_mode": "shared_causal_initialization",
    }


def _event(
    case: str, label: str, source: float, receiver: float, knots: _Knots
) -> dict:
    """Integrate independently of the fitter, restarting at every slope change."""
    time = np.arange(_END + 1, dtype=float)
    schedule = ((0, 0.0), *knots, (_END, 0.0))
    drive = np.interp(time, *zip(*schedule, strict=True))
    initial = [source, receiver, source]
    if case == "cascade":
        initial.append(source)
    y = np.empty((len(initial), time.size))
    y[:, 0] = initial

    def rhs(t: float, state: np.ndarray) -> list[float]:
        x, r, memory = state[:3]
        u = float(np.interp(t, time, drive))
        forcing = u if case == "linear" else u / (1 + 0.08 * u)
        out = memory
        if case == "cooperative":
            out = 2 * memory**3 / (1 + memory**3)
        elif case == "saturating":
            out = 2 * memory / (1 + memory)
        elif case == "cascade":
            out = state[3]
        result = [
            (1 + forcing - x) / 2.5,
            (0.7 + 1.15 * out - r) / 3.5,
            (x - memory) / 4,
        ]
        if case == "cascade":
            result.append((memory - out) / 4.5)
        return result

    for (a, _), (b, _) in pairwise(schedule):
        samples = slice(a + 1, b + 1)
        result = solve_ivp(
            rhs,
            (a, b),
            y[:, a],
            method="DOP853",
            t_eval=time[samples],
            rtol=1e-11,
            atol=1e-13,
        )
        if not result.success or not np.array_equal(result.t, time[samples]):
            raise ArithmeticError(f"Incomplete synthetic integration for {label}")
        y[:, samples] = result.y
    if not np.isfinite(y).all() or np.any(y < 0):
        raise ArithmeticError(f"Invalid synthetic state for {label}")
    return {
        "trajectory_id": label,
        "time": time.tolist(),
        "inputs": {"drive": drive.tolist()},
        "targets": {"source": y[0].tolist(), "receiver": y[1].tolist()},
        "auxiliaries": {},
        "covariates": {},
    }


def _pairs(case: str, prefix: str, schedules: tuple[_Schedule, ...]) -> list[dict]:
    if case not in cases():
        raise ValueError("Unknown synthetic transfer case")
    return [
        _event(case, f"{prefix}_{i:02d}_{arm}", 1.0, receiver, drive)
        for i, (receiver, knots) in enumerate(schedules)
        for arm, drive in (("off", ()), ("on", knots))
    ]


def train_case(case: str) -> tuple[dict, list[dict]]:
    """Three disjoint pulse comparisons and a separate high unforced start."""
    rows = _pairs(case, "train", _TRAIN)
    rows.append(_event(case, "train_relaxation", 3.2, 1.9, ()))
    return _contract(), rows


def audit_case(case: str) -> list[dict]:
    """Two new comparisons for the independently locked equations and fit."""
    return _pairs(case, "audit", _AUDIT)
