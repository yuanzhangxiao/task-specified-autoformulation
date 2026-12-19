"""Budget decisions from distinct, sampled-feasible iterates on one fixed grid."""

from __future__ import annotations

from collections import deque
from math import isfinite

import numpy as np

WINDOW = 4
FTOL = 1e-8  # Same objective tolerance as the pinned TRF implementation.
GAIN = FTOL**0.5
POLICY = {
    "protocol": "progress-budget-2",
    "window": WINDOW,
    "gain": GAIN,
    "grace_windows": 1,
    "stale_sweeps": 2,
    "restart_scale": 0.25,
    "retain_soft_checkpoint_on_failed_replay": True,
    "scope": "per start including protection and a single bounded retry",
}


class Monitor:
    """Let TRF continue in place only at a soft limit with evidence of progress.

    A callback arrives *after* the finite differences for the accepted point.
    Retain the last sweep's admissibility records and match the actual iterate.
    A derivative probe or a rejected trial alone cannot improve this history.
    """

    def __init__(self, units: np.ndarray, soft: int, hard: int):
        if not 0 < soft <= hard or not len(units):
            raise ValueError("Invalid progress limits or no free parameters")
        self.soft = self.boundary = soft
        self.hard = hard
        self.units = units
        self.sweep = 1 + len(units)
        self.recent = deque(maxlen=self.sweep + 1)
        self.history = deque(maxlen=2 * WINDOW + 1)
        self.calls = 0
        self.accepted_count = 0
        self.grace = False
        self.valid = False
        self.decisions: list[dict] = []

    def evaluated(self, x: np.ndarray, loss: float | None) -> None:
        """Save admissible scores only. The supplied starting vector is the baseline."""
        self.calls += 1
        valid = loss is not None and isfinite(loss) and loss >= 0
        self.recent.append((x.tobytes(), loss if valid else None))
        if self.calls == 1 and valid:
            self.valid = True
            self.history.append((1, x.copy(), loss))

    def accepted(self, intermediate_result) -> None:
        """SciPy's callback dispatch relies on the name intermediate_result."""
        x = intermediate_result.x
        key = x.tobytes()
        loss = next((v for k, v in reversed(self.recent) if k == key), None)
        self.valid = loss is not None
        if self.valid and (
            not self.history or not np.array_equal(self.history[-1][1], x)
        ):
            self.history.append((self.calls, x.copy(), loss))
            self.accepted_count += 1

    def _gain(self, start: int, end: int) -> float:
        a, b = self.history[start][2], self.history[end][2]
        return (a - b) / max(a, 64 * np.finfo(float).eps)

    def _step(self, end: int) -> float:
        a, b = self.history[end - 1][1], self.history[end][1]
        unit = np.maximum(self.units, np.maximum(abs(a), abs(b)))
        return float(np.max(abs(a / unit - b / unit)))

    def _decision(self) -> dict:
        n = len(self.history)
        info = {"calls": self.calls, "accepted": self.accepted_count}
        if not self.valid or not n:
            return info | {"reason": "no_feasible_iterate"}
        info["loss"] = self.history[-1][2]
        if self.calls - self.history[-1][0] > 2 * self.sweep:
            return info | {"reason": "stale"}
        if n <= WINDOW:
            return info | {"reason": "short_history"}
        gain = self._gain(-1 - WINDOW, -1)
        info["gain"] = float(gain)
        if gain >= GAIN:
            return info | {"reason": "productive"}
        if n <= 2 * WINDOW:
            return info | {"reason": "short_history"}
        prior = self._gain(0, WINDOW)
        shrinking = self._step(-1) < 0.8 * self._step(-1 - WINDOW)
        info.update(previous_gain=float(prior), shrinking=shrinking)
        if not self.grace and (prior >= GAIN or shrinking):
            return info | {"reason": "settling"}
        return info | {"reason": "stalled" if prior < GAIN else "grace_used"}

    def allow(self) -> bool:
        """Charge every residual, granting at most four more sweeps at a time."""
        if self.calls < self.boundary:
            return True
        if self.calls >= self.hard:
            return False
        record = self._decision()
        if record["reason"] in {"productive", "settling"}:
            self.grace |= record["reason"] == "settling"
            self.boundary = min(self.hard, self.calls + WINDOW * self.sweep)
        self.decisions.append(record | {"through": self.boundary})
        return self.boundary > self.calls

    def receipt(self) -> dict:
        return {
            "soft": self.soft,
            "hard": self.hard,
            "calls": self.calls,
            "accepted": self.accepted_count,
            "decisions": self.decisions,
        }


def retry_starts(original: dict, declared: dict, warm: list[dict]) -> tuple[list, list]:
    """Perturb only plateaued lineages. Retry grid errors at their own endpoint."""
    starts = [dict(w) for w in warm]
    restarted = []
    for i, parameters in enumerate(starts):
        last = next(
            a
            for a in reversed(original["attempts"])
            if a["stage"] == "pooled" and a["start"] == i
        )
        decisions = last.get("progress", {}).get("decisions", [])
        if (
            last["stop"] != "budget"
            or "report" not in last
            or not decisions
            or decisions[-1]["reason"] not in {"stalled", "stale"}
        ):
            continue
        rng = np.random.default_rng([original["seed"], i, 1])
        free = sorted(set(parameters) - original["support"]["fixed"].keys())
        for name in free:
            scale = max(abs(declared[name]), abs(parameters[name]), 0.01)
            parameters[name] += (
                POLICY["restart_scale"] * scale * rng.choice([-1, 1]).item()
            )
        if (
            not all(map(isfinite, parameters.values()))
            or parameters in warm
            or parameters in starts[:i]
        ):
            starts[i] = warm[i]
        else:
            restarted.append(i)
    return starts, restarted


def account(first: dict, retry: dict, primary: int, reserve: int) -> dict:
    """Audit both lineages, including declined retries, before exposing a fit."""
    from autoformalism.research.adaptive_fitting import remaining

    total = primary + reserve
    size = len(first.get("starts", []))
    second = (
        retry["result"]
        if retry["status"] == "recovered"
        else retry.get("declined_result")
    )
    attempts = first["attempts"]
    left = remaining(attempts, total, size)
    if (
        size > 2
        or first["calls_per_start"] != total
        or sum(left) + first["search_calls"] != size * total
        or (second or {}).get("search_calls", 0) != retry["search_calls"]
    ):
        raise ValueError("Inconsistent progress accounting")
    if second is not None:
        if (
            len(second["starts"]) != size
            or second["calls_per_start"] != min(reserve, min(left))
            or retry["calls_per_start"] != second["calls_per_start"]
        ):
            raise ValueError("Wrong remaining retry allowance")
        remaining(second["attempts"], second["calls_per_start"], size)
        attempts = attempts + second["attempts"]
    unspent = remaining(attempts, total, size)
    if sum(unspent) + first["search_calls"] + retry["search_calls"] != size * total:
        raise ValueError("Inconsistent total search cost")
    decisions = []
    for a in attempts:
        rescue = a.get("start_recovery", {})
        # With no replacement solve, the attempt itself is the original.
        if rescue.get("restart") is not None:
            decisions.extend(rescue.get("original_progress", {}).get("decisions", []))
        decisions.extend(a.get("progress", {}).get("decisions", []))
    return {
        "protocol": POLICY["protocol"],
        "limit": total,
        "after_first": left,
        "unspent": unspent,
        "decisions": [d["reason"] for d in decisions],
        "restarted": retry.get("restarted", []),
        "borrowed": sum(max(0, reserve - n) for n in left),
    }
