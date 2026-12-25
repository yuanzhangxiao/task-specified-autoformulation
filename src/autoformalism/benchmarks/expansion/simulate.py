"""Reference integration on every knot interval of the published input interpolant."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.expansion.events import Event, clock, input_knots
from autoformalism.benchmarks.expansion.systems import System

REFERENCE = {"method": "DOP853", "rtol": 1e-11, "atol": 1e-13}
CHECK = {"method": "LSODA", "rtol": 1e-11, "atol": 1e-13}


@dataclass(frozen=True)
class Run:
    """Clean reference for one system, law and event list."""

    system: str
    law: str
    event_ids: tuple[str, ...]
    time: np.ndarray  # (n_knots,)
    inputs: np.ndarray  # (n_inputs, n_events, n_knots)
    states: np.ndarray  # (n_states, n_events, n_knots)
    outputs: dict[str, np.ndarray]  # key -> (n_events, n_knots)

    def column(self, event_id: str) -> int:
        return self.event_ids.index(event_id)


def initial_states(system: System, law: str, events: list[Event]) -> np.ndarray:
    """Shared preparation; only declared observed coordinates move (canonical units)."""
    prep = system.preparation(law)
    x0 = np.repeat(prep[:, None], len(events), axis=1)
    unit = system.shift_unit()
    index = system.state_index
    for j, event in enumerate(events):
        for key, amount in event.shift:
            if key not in system.shift_keys:
                raise ValueError(f"{event.event_id}: {key} cannot be shifted")
            x0[index[key], j] += amount * unit[key]
    return x0


def integrate(
    system: System, law: str, events: list[Event], settings: dict | None = None
) -> Run:
    """Restart the solver on each knot interval; the input is affine inside it."""
    s = settings or REFERENCE
    time = clock(system)
    u = input_knots(system, events)
    x = initial_states(system, law, events)
    n_states, n_events = x.shape
    states = np.empty((n_states, n_events, len(time)))
    states[..., 0] = x
    y = x.ravel()
    for i in range(len(time) - 1):
        h = time[i + 1] - time[i]
        left, right = u[..., i], u[..., i + 1]

        def f(t, flat, left=left, right=right, h=h):
            drive = left + (t / h) * (right - left)
            return system.rhs(flat.reshape(n_states, n_events), drive, law).ravel()

        sol = solve_ivp(
            f, (0.0, h), y, method=s["method"], rtol=s["rtol"], atol=s["atol"]
        )
        if not sol.success or sol.t[-1] != h:
            raise RuntimeError(
                f"{system.key}/{law}: integration failed on interval {i}: {sol.message}"
            )
        y = sol.y[:, -1]
        if not np.all(np.isfinite(y)):
            raise RuntimeError(f"{system.key}/{law}: nonfinite state on interval {i}")
        states[..., i + 1] = y.reshape(n_states, n_events)
    outputs = system.output_values(states, u)
    return Run(
        system.key, law, tuple(e.event_id for e in events), time, u, states, outputs
    )
