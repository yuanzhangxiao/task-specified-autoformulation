"""Bound total work in a single comparison worker, with no changes to the fitter."""

from __future__ import annotations

import signal
import time
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from autoformalism.research.trajectory_function_fitting import _Rollout


class Exhausted(BaseException):
    """Escape even the optimizers that catch numerical exceptions and retry."""


@dataclass
class Budget:
    """Count every launched panel, including failed calls and independent checks.

    A batch may include multiple trajectories or intervention removals. CPU
    additionally charges construction, derivative work and the inner solves.
    One worker process owns the entire decision, without nested executors.
    """

    batches: int
    seconds: int
    used: int = 0
    trajectories: int = 0

    def snapshot(self) -> dict:
        return {"batches": self.used, "trajectories": self.trajectories}

    def charge(self, count: int) -> None:
        if self.used >= self.batches:
            raise Exhausted("rollout_batch_limit")
        self.used += 1
        self.trajectories += count

    @contextmanager
    def measure(self):
        """Apply one limit across the control, screen, challenger and verification."""
        if any(type(x) is not int or x <= 0 for x in (self.batches, self.seconds)):
            raise ValueError("Expected positive integer ceilings")
        if signal.getitimer(signal.ITIMER_PROF) != (0.0, 0.0):
            raise RuntimeError("Cannot share a CPU timer")
        previous = signal.getsignal(signal.SIGPROF)
        original = _Rollout.run

        def counted(model, records, params):
            self.charge(len(records))
            return original(model, records, params)

        def stop(*_):
            raise Exhausted("process_cpu_limit")

        self.started = time.process_time()
        with patch.object(_Rollout, "run", counted):
            signal.signal(signal.SIGPROF, stop)
            try:
                signal.setitimer(signal.ITIMER_PROF, self.seconds)
                yield self
                if self.elapsed() > self.seconds:
                    stop()
            finally:
                signal.setitimer(signal.ITIMER_PROF, 0)
                signal.signal(signal.SIGPROF, previous)

    def elapsed(self) -> float:
        return time.process_time() - self.started
