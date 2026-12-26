"""Reference integration on every knot interval of the published input interpolant.

Events are integrated one at a time. An adaptive solver chooses its steps from the
whole state vector, so integrating a batch would let one event change the last
digits of another. One event at a time, training data are identical whether or not
any other schedule exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from autoformalism.benchmarks.expansion.events import Event, clock, event_knots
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

    def output(self, key: str, event_id: str) -> np.ndarray:
        return self.outputs[key][self.column(event_id)]


def initial_state(system: System, law: str, event: Event) -> np.ndarray:
    """Shared preparation; only declared observed coordinates move (canonical units)."""
    x0 = system.preparation(law)
    unit = system.shift_unit()
    for key, amount in event.shift:
        if key not in system.shift_keys:
            raise ValueError(f"{event.event_id}: {key} cannot be shifted")
        x0[system.state_index[key]] += amount * unit[key]
    return x0


def solve(
    system: System,
    law: str,
    time: np.ndarray,
    u: np.ndarray,
    x0: np.ndarray,
    settings: dict | None = None,
) -> np.ndarray:
    """States (n_states, n_knots) of one event, restarted on every knot interval."""
    s = settings or REFERENCE
    y = np.asarray(x0, dtype=float)
    states = np.empty((len(y), len(time)))
    states[:, 0] = y
    for i in range(len(time) - 1):
        h = time[i + 1] - time[i]
        left, right = u[:, i : i + 1], u[:, i + 1 : i + 2]

        def f(t, x, left=left, right=right, h=h):
            drive = left + (t / h) * (right - left)
            return system.rhs(x[:, None], drive, law)[:, 0]

        sol = solve_ivp(
            f, (0.0, h), y, method=s["method"], rtol=s["rtol"], atol=s["atol"]
        )
        if not sol.success or sol.t[-1] != h or not np.all(np.isfinite(sol.y[:, -1])):
            raise RuntimeError(
                f"{system.key}/{law}: integration failed on interval {i}: {sol.message}"
            )
        y = sol.y[:, -1]
        states[:, i + 1] = y
    return states


def integrate(
    system: System, law: str, events: list[Event], settings: dict | None = None
) -> Run:
    """Integrate each event on its own and collect the arrays."""
    time = clock(system)
    inputs, states, outputs = [], [], []
    for event in events:
        u = event_knots(system, event)
        x = solve(system, law, time, u, initial_state(system, law, event), settings)
        inputs.append(u)
        states.append(x)
        outputs.append(system.output_values(x, u))
    return Run(
        system.key,
        law,
        tuple(e.event_id for e in events),
        time,
        np.stack(inputs, axis=1),
        np.stack(states, axis=1),
        {k: np.stack([o[k] for o in outputs]) for k in outputs[0]},
    )
