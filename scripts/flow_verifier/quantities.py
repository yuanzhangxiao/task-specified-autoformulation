"""Assess explicit size clauses separately from descriptive shape diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier import measurement, training

from . import features


@dataclass(frozen=True)
class Limit:
    """A constraint on a sampled response of one public target across events."""

    target: str
    bound: features.Bound

    @classmethod
    def read(cls, obj: dict, targets: tuple[str, ...]) -> Limit:
        ids.exact(obj, {"target", "feature", "lower", "upper", "role"})
        if obj["target"] not in targets:
            raise ValueError("Unknown response target")
        return cls(
            obj["target"],
            features.Bound(**{k: v for k, v in obj.items() if k != "target"}),
        )


def together(verdicts: list[str]) -> str:
    if "conflict" in verdicts:
        return "conflict"
    return (
        "consistent" if verdicts and set(verdicts) == {"consistent"} else "unresolved"
    )


@dataclass(frozen=True)
class Observations:
    sampled: tuple[np.ndarray, ...]
    clocks: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]
    sd: dict[str, float]
    radii: dict[str, float]

    @classmethod
    def build(cls, t: training.Training, law: dict, critical: float) -> Observations:
        b = t.brief
        sd = {y: measurement.noise(law, b.keys[y]) for y in b.y}
        if (
            not features.number(critical)
            or critical < 0
            or (not critical and any(sd.values()))
        ):
            raise ValueError("Missing simultaneous calibration")
        masks = np.split(t.measured, np.cumsum(t.data.mesh.batch.sizes)[:-1])
        sampled, clocks, values = [], [], []
        for row, m in zip(t.rows, masks, strict=True):
            idx = np.flatnonzero(np.r_[True, m])
            sampled.append(idx)
            clocks.append(np.asarray(row["time"])[idx])
            values.append(
                np.array([np.asarray(row["targets"][b.keys[y]])[idx] for y in b.y])
            )
        return cls(
            tuple(sampled),
            tuple(clocks),
            tuple(values),
            sd,
            {y: v * critical for y, v in sd.items()},
        )

    def trace(self, y: str, index: int, predicted):
        """Elapsed time and signed change relative to the exact measured start."""
        k = list(self.sd).index(y)
        time = self.clocks[index]
        observed = self.values[index][k]
        fitted = np.asarray(predicted[index])[k, self.sampled[index]]
        if fitted[0] != observed[0]:
            raise ValueError("Changed measured starting value")
        return time - time[0], observed - observed[0], fitted - fitted[0]

    def verify(self, limit: Limit, predicted) -> dict:
        """An interval binds every recorded event for that target.

        Keep contrary observations distinct from claims about a fitted equation.
        """
        y = limit.target
        if len(predicted) != len(self.sampled) or y not in self.sd:
            raise ValueError("Missing prediction or target")
        events = [
            features.assess(*self.trace(y, i, predicted), self.radii[y], limit.bound)
            for i in range(len(predicted))
        ]
        return {
            "source": y,
            "target": y,
            "kind": limit.bound.feature,
            "role": limit.bound.role,
            "basis": "explicit_interval",
            "status": together([r["model"]["status"] for r in events]),
            "observed": together([r["observations"]["status"] for r in events]),
            "veto": False,
            "events": events,
        }

    def diagnostics(self, predicted) -> list[dict]:
        """Fitted data are never used to decide which features to request."""
        if len(predicted) != len(self.sampled):
            raise ValueError("Missing event")
        out = []
        for i in range(len(predicted)):
            for y in self.sd:
                time, x, z = self.trace(y, i, predicted)
                r = features.point_errors(time, x, z, self.radii[y])
                scale = float(max(abs(x)))
                out.append(
                    {
                        "event": i,
                        "target": y,
                        "peak_relative": r["peak_error"] / scale if scale else None,
                        "time_relative": r["time_error"] / float(time[-1])
                        if r["time_error"] is not None
                        else None,
                        **r,
                    }
                )
        return out
