"""Experiment boundary for fitting inputs, forecast requests and sealed arrays."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[1] / "docs/PHASE_C_TRANSFER_HYBRID_PLAN.md"
REG = "2ee4006d8a556d180d86ee13137fd08b9b423ca651b86daacea7635dca47be68"
SEEDS = (617, 829)
ARMS = ("D", "L", "LF")


def sources(*modules: str) -> dict:
    """Neither the dataset identity nor the surrounding Git branch configures search."""
    if ids.sha(PLAN) != REG:
        raise ValueError("Mismatched transfer plan")
    return {m: ids.sha(HERE / (m + ".py")) for m in ("records", *modules)}


def save(path: Path, **arrays: np.ndarray) -> str:
    """Write fixed-order, deterministic, object-free NumPy archives. Never replace."""
    buf = io.BytesIO()
    if not arrays or any(
        a.dtype.kind not in "ifu" or not np.isfinite(a).all() for a in arrays.values()
    ):
        raise ValueError("Need finite numeric arrays")
    np.savez(buf, **dict(sorted(arrays.items())))
    blob = buf.getvalue()
    key = hashlib.sha256(blob).hexdigest()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_symlink():
        raise ValueError("Unsafe destination")
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(blob)
    if ids.sha(path) != key:
        raise ValueError("Conflicting checkpoint")
    return key


def load(path: Path, key: str, *fields: str) -> tuple[np.ndarray, ...]:
    if ids.sha(path) != key:
        raise ValueError("Input digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        if sorted(data.files) != sorted(fields):
            raise ValueError("Unexpected fields")
        values = tuple(data[k] for k in fields)
    if any(x.dtype.kind not in "ifu" or not np.isfinite(x).all() for x in values):
        raise ValueError("Invalid numeric input")
    return values


def check(x: np.ndarray) -> None:
    if (
        x.ndim != 3
        or not 1 <= x.shape[2] <= 12
        or x.shape[0] < 1
        or x.shape[1] < 8
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected events, ticks, supplied signals")


@dataclass(frozen=True)
class Sample:
    """The y matrix cannot supply a column to the forecasting routine."""

    x: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        check(self.x)
        if (
            self.y.shape != self.x.shape[:2]
            or self.y.dtype.kind != "f"
            or not np.isfinite(self.y).all()
        ):
            raise ValueError("Training sample dimensions")

    @property
    def rms(self):
        v = np.sqrt(np.mean(self.x**2, axis=(0, 1)))
        return np.where(v > 0, v, 1.0)


@dataclass(frozen=True)
class Training:
    """Reserve entire events or the last part of a continuous record."""

    full: Sample
    groups: np.ndarray
    description: str
    dt: float

    def __post_init__(self):
        if (
            self.groups.dtype.kind not in "iu"
            or self.groups.shape != (len(self.full.x),)
            or not self.description.isprintable()
            or not self.description.strip()
            or not 0 < self.dt < np.inf
            or self.full.x.shape[1] < 16
        ):
            raise ValueError("Invalid training protocol")

    def split(self) -> tuple[Sample, np.ndarray]:
        """Return the inner fitting sample and the selection mask on full."""
        x, y = self.full.x, self.full.y
        mask = np.zeros_like(y, dtype=bool)
        if len(x) == 1:
            cut = 3 * x.shape[1] // 4
            mask[:, cut:] = True
            return Sample(x[:, :cut], y[:, :cut]), mask
        for g in np.unique(self.groups):
            rows = np.flatnonzero(self.groups == g)
            if len(rows) < 2:
                raise ValueError("Cannot split singleton group")
            mask[rows[3 * len(rows) // 4 :]] = True
        return Sample(x[~mask[:, 0]], y[~mask[:, 0]]), mask


@dataclass(frozen=True)
class Request:
    """A forecast uses only commands. A continuation includes the original prefix."""

    x: np.ndarray
    cut: int

    def __post_init__(self):
        check(self.x)
        if type(self.cut) is not int or not 0 <= self.cut < self.x.shape[1]:
            raise ValueError("Invalid scoring offset")


def training(root: Path, key: str, spec: dict) -> Training:
    ids.exact(spec, {"training", "description", "dt", "command", "cut", "answers"})
    x, y, g = load(
        root / "train" / (key + ".npz"), spec["training"], "x", "y", "groups"
    )
    return Training(Sample(x, y), g, spec["description"], spec["dt"])


def request(root: Path, key: str, spec: dict) -> Request:
    (x,) = load(root / "command" / (key + ".npz"), spec["command"], "x")
    return Request(x, spec["cut"])


def release(root: Path, pin: str) -> dict:
    p = ids.read(root / "design.json", pin)
    if p["plan"] != REG or any(
        len(k) != 24 or set(k) - set("0123456789abcdef") for k in p["cases"]
    ):
        raise ValueError("Invalid released design")
    return p
