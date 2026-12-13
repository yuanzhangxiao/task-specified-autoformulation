"""Constrained variable projection for the training-only T2 revision pilot."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.feasible_readout import Readout
from autoformalism.research.revision_rate_coordinates import identify
from autoformalism.research.revision_search import (
    MARGIN_SD,
    ResponseObjective,
    _bounded,
)
from autoformalism.research.trajectory_function_fitting import _residual

POLICIES = ("control", "block", "resolved", "ratio")


def removals(obj: ResponseObjective) -> list:
    """Use exactly the active schedules eligible for the meal removal audit."""
    e = obj.engine
    drivers = [
        r["source"] for r in e.contract["directions"] if r["kind"] == "causal_response"
    ]
    if len(drivers) != 1:
        raise ValueError("Expected one intervention audit")
    source = drivers[0]
    result = []
    for row in e.rows:
        values = row.inputs[source]
        if values[0] == 0 and min(values) >= 0 and max(values) > 0:
            result.append(
                row.model_copy(
                    update={"inputs": row.inputs | {source: [0.0] * len(values)}}
                )
            )
    if not result:
        raise ValueError("No intervention records")
    return result


class Projected:
    """Roll out the fixed equations and solve the isolated readout at each trial."""

    def __init__(self, obj: ResponseObjective):
        self.obj = obj
        e = obj.engine
        if len(obj.adjust) != 1:
            raise ValueError("A single profiled output is required")
        j, _, _, floor = obj.adjust[0]
        self.rate = identify(obj)
        self.n = len(e.records)
        extra = removals(obj)
        self.records = e.records + [e.model.record(r) for r in extra]
        self.readout = Readout(e, e.names[j], self.records)
        self.active = e.free.copy()
        self.active[self.readout.indices] = False
        self.weight = obj.pooled[j]
        # On recorded schedules the baseline component is available. The
        # existing conditional audit only requires the total target >= 0.
        self.floor = np.concatenate([floor, np.zeros(sum(len(r.time) for r in extra))])
        self.floor += MARGIN_SD * e.scale[j]

    def residual(self, x: np.ndarray) -> tuple[np.ndarray, bool]:
        """Only observed targets enter the loss. Restore physical coordinates."""
        e = self.obj.engine
        values = e.model.run(self.records, x)
        self.readout.project(values, x, self.weight, self.floor)
        obs = values[: self.n]
        valid = e._admissible(obs) and all(
            np.min(y) >= -1e-10 for y, _ in values[self.n :]
        )
        return self.obj.residual(_residual(obs, e.obs, e.scale), True), valid

    def solve(self, initial: np.ndarray, policy: str, limit: int) -> dict:
        """Keep independent trial histories and count finite differences in the cap."""
        if policy not in POLICIES or limit < 1:
            raise ValueError("Unknown policy or invalid limit")
        e = self.obj.engine
        scale = np.maximum(e.units, abs(initial))
        if policy == "control":
            old = e.units
            try:
                e.units = scale
                return _bounded(self.obj, initial, True, limit)
            finally:
                e.units = old
        rate, active = self.rate, self.active
        low, high = self.obj.low.copy(), self.obj.high.copy()
        z = initial.copy()
        if policy in ("resolved", "ratio"):
            high[rate.index] = np.log(rate.scale * rate.maximum)
            if rate.value(z) > rate.maximum:
                z = rate.change(z, rate.maximum)
        if policy == "ratio":
            scale[list(rate.gains)] /= rate.value(z)
            z = rate.encode(z)
        calls = failures = 0
        best, loss = None, np.inf
        projection = {}

        def residual(trial: np.ndarray) -> np.ndarray:
            nonlocal calls, failures, best, loss
            if calls >= limit:
                raise TimeoutError
            calls += 1
            x = z.copy()
            x[active] = trial
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    if policy == "ratio":
                        x = rate.decode(x)
                    r, valid = self.residual(x)
                    score = float(r @ r / e.obs.size)
                    if not np.isfinite(score) or not np.isfinite(x).all():
                        raise ArithmeticError
            except (ArithmeticError, np.linalg.LinAlgError):
                failures += 1
                return np.full(self.obj.size, 1e10)
            projection[trial.tobytes()] = x
            if valid and score < loss:
                best, loss = x, score
            return r

        stop = "numerical_failure"
        terminal = None
        try:
            result = least_squares(
                residual,
                np.clip(z[active], low[active], high[active]),
                bounds=(low[active], high[active]),
                x_scale=scale[active],
            )
            if not result.success:
                stop = "solver_limit"
            elif (x := projection.get(result.x.tobytes())) is not None:
                stop = result.message
                terminal = {"parameters": dict(zip(e.keys, x.tolist(), strict=True))}
                e.replay(terminal)
        except TimeoutError:
            stop = "budget"
        except (ArithmeticError, np.linalg.LinAlgError):
            stop = "numerical_failure"
        return {
            "parameters": None
            if best is None
            else dict(zip(e.keys, best.tolist(), strict=True)),
            "terminal": terminal,
            "calls": calls,
            "failures": failures,
            "stop": stop,
            "objective": loss if best is not None else None,
        }
