"""Sparse target observations that keep the complete forcing clock.

The shared public schema stores every channel on one clock, so dropping target
readings there would also drop input knots and change the experiment. A sparse row
keeps the full clock and every input knot, marks where the targets were read, and
stores only real readings. No placeholder ever stands in for a missing one.

Noise is drawn on the full grid first and thinned afterwards, so the same
acquisition underlies every stride.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from autoformalism.data.models import Trajectory
from autoformalism.fitting.public_fitting import content_sha256, unpack_split
from autoformalism.schemas.base import FiniteFloat, Identifier, StrictSchema
from autoformalism.schemas.public_fitting import PublicSplit

REPRESENTATION = "sparse-targets-1"
STRIDES = (1, 2, 4)


class SparseTrajectory(StrictSchema):
    """Inputs on every knot; targets only at the marked knots."""

    trajectory_id: str = Field(min_length=1)
    time: tuple[FiniteFloat, ...] = Field(min_length=2)
    observed: tuple[bool, ...] = Field(min_length=2)
    targets: Mapping[Identifier, tuple[FiniteFloat, ...]] = Field(min_length=1)
    auxiliaries: Mapping[Identifier, tuple[FiniteFloat, ...]] = Field(
        default_factory=dict
    )
    external_inputs: Mapping[Identifier, tuple[FiniteFloat, ...]] = Field(
        default_factory=dict
    )
    fixed_covariates: Mapping[Identifier, FiniteFloat] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_arrays(self):
        if any(b <= a for a, b in zip(self.time[:-1], self.time[1:], strict=True)):
            raise ValueError("time must be strictly increasing")
        if len(self.observed) != len(self.time):
            raise ValueError("the mask must cover the forcing clock")
        if not (self.observed[0] and self.observed[-1]):
            raise ValueError("the start and the end must be observed")
        for channels in (self.auxiliaries, self.external_inputs):
            if any(len(v) != len(self.time) for v in channels.values()):
                raise ValueError("inputs must cover the forcing clock")
        count = sum(self.observed)
        if any(len(v) != count for v in self.targets.values()):
            raise ValueError("one value per marked reading is required")
        return self


class SparseSplit(StrictSchema):
    """A training split with sparse targets. Held-out data are never thinned."""

    name: Literal["train"] = "train"
    representation: Literal["sparse-targets-1"] = REPRESENTATION
    fingerprint: str = Field(min_length=1)
    rows: tuple[SparseTrajectory, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_rows(self):
        ids = [row.trajectory_id for row in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate trajectory identifier")
        return self


def mask(samples: int, stride: int) -> np.ndarray:
    """Every ``stride``-th knot, always with the first and the last."""
    if stride not in STRIDES:
        raise ValueError(f"stride must be one of {STRIDES}")
    keep = np.zeros(samples, dtype=bool)
    keep[::stride] = True
    keep[-1] = True
    return keep


def thin(split: PublicSplit, stride: int) -> SparseSplit:
    """Drop target readings only. Clock, inputs and covariates stay untouched."""
    if split.name != "train":
        raise ValueError("only training observations are thinned")
    rows = []
    for row in split.rows:
        keep = mask(len(row.time), stride)
        data = row.model_dump(mode="json")
        data["observed"] = keep.tolist()
        data["targets"] = {
            k: np.asarray(v)[keep].tolist() for k, v in data["targets"].items()
        }
        rows.append(data)
    return SparseSplit(fingerprint=content_sha256(rows), rows=rows)


def mask_law(samples: int, stride: int) -> dict:
    """Public statement of the sampling rule."""
    return {
        "representation": REPRESENTATION,
        "target_stride": stride,
        "observed_samples": int(mask(samples, stride).sum()),
        "clock_samples": samples,
        "start_and_end_observed": True,
        "same_for_every_target": True,
        "forcing_clock": "complete",
    }


def trajectories(
    split: PublicSplit | SparseSplit,
) -> Iterator[tuple[Trajectory, np.ndarray]]:
    """Rows for the project simulator with the mask of real readings.

    Missing readings are NaN here, never zero, so any consumer that touches one
    fails visibly. The simulator uses the observed start only.
    """
    if isinstance(split, PublicSplit):
        for row in unpack_split(split).trajectories:
            yield row, np.ones(len(row.time), dtype=bool)
        return
    for row in split.rows:
        keep = np.asarray(row.observed)
        targets = {}
        for name, values in row.targets.items():
            targets[name] = np.full(len(row.time), np.nan)
            targets[name][keep] = values
        yield (
            Trajectory(
                trajectory_id=row.trajectory_id,
                time=np.asarray(row.time, dtype=float),
                targets=targets,
                auxiliaries={k: np.asarray(v) for k, v in row.auxiliaries.items()},
                external_inputs={
                    k: np.asarray(v, dtype=float)
                    for k, v in row.external_inputs.items()
                },
                fixed_covariates=dict(row.fixed_covariates),
                derivatives={},
            ),
            keep,
        )
