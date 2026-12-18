"""Common, testable links between a cell process and an annual event intensity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts import deg_events as events
from scripts import deg_finite as finite
from scripts import deg_library as library
from scripts import deg_simulation as sim
from scripts.deg_blood import sha

T = np.asarray(events.CENTERS, dtype=float)
MID = events.CENTERS.index(50)
WEEKLY = sim.SHIFT
SCHEME = "reproductive-lag"


def load_panel(root: Path, source: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Check all upstream artifacts before extracting counts."""

    def checked(path: Path) -> dict:
        with np.load(path, allow_pickle=False) as archive:
            if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
                raise ValueError("Damaged panel")
            return dict(archive)

    if source == "weekly":
        ref = checked(root / "panel.npz")
        np.testing.assert_array_equal(ref["centers"], T)
        return ref["counts"], ref["flows"]
    if source != "d2":
        raise ValueError("Unknown source")
    folder = root / "d2"
    manifest = json.loads((folder / "manifest.json").read_text())
    if (
        manifest["scheme"] != SCHEME
        or manifest["lock"] != sha(library.LOCK)
        or manifest["finite"] != sha(Path(finite.__file__))
        or manifest["code"] != sha(Path(library.__file__))
    ):
        raise ValueError("D2 lock mismatch")
    series = [checked(folder / f"t{c}.npz")["counts"] for c in events.CENTERS]
    return np.stack(series), None


def midpoint(y: np.ndarray) -> np.ndarray:
    """Integrate linearly interpolated annual censuses over each single year."""
    return (y[..., :-1, :] + y[..., 1:, :]) / 2


def shapes(counts: np.ndarray, flows: np.ndarray | None) -> dict[str, np.ndarray]:
    """Produce midpoint-by-age intensities. Retain the distinction from diagnoses."""
    if (
        counts.ndim != 4
        or counts.shape[2:] != (101, 5)
        or np.any(counts[..., 0] <= 0)
        or np.any(np.diff(counts, axis=-1) > 0)
        or counts.min() < 0
        or not np.isfinite(counts).all()
    ):
        raise ValueError("Invalid counts")
    cumulative = counts[..., 1:] / counts[..., :1]
    tail = midpoint(cumulative.mean(axis=1))
    out = {}
    for j in range(4):
        out[f"stock{j + 1}"] = tail[..., j]
        out[f"contact{j + 1}"] = midpoint(
            (cumulative[..., j : j + 1] * (1 - cumulative[..., j : j + 1])).mean(axis=1)
        )[..., 0]
    # Exact counts in each precursor state 0, 1, 2, 3.
    parents = midpoint(-np.diff(counts.mean(axis=1), axis=-1))
    if flows is None:
        # Expected daughters per parent before niche thinning, using renewal growth.
        growth = finite.coefficients(WEEKLY, SCHEME, 100)[:, 1]
        division = 2 * growth.reshape(100, 52).sum(axis=1)
        opportunity = parents * division[None, :, None]
    else:
        if flows.shape != (*counts.shape[:2], 100, 2, 4):
            raise ValueError("Wrong event axes")
        if (flows < 0).any() or (flows[:, :, :, 0] < flows[:, :, :, 1]).any():
            raise ValueError("Invalid mutation draws")
        opportunity = flows[:, :, :, 0].mean(axis=1)
    for j in range(4):
        out[f"hit{j + 1}"] = WEEKLY.mutation * opportunity[..., j]
    for lo in range(1, 4):
        for hi in range(lo, 4):
            out[f"band{lo}{hi}"] = np.maximum(0.0, tail[..., lo - 1] - tail[..., hi])
    return out


def group(x: np.ndarray, end: int = 95) -> np.ndarray:
    """Average annual intensities over closed adult bands and the one open group."""
    if x.shape[-1] != 100 or end not in (90, 95, 100):
        raise ValueError("Need ages 0 through 99 and a supported tail")
    closed = x[..., 25:85].reshape(*x.shape[:-1], 12, 5).mean(axis=-1)
    return np.concatenate(
        (closed, x[..., 85:end].mean(axis=-1, keepdims=True)), axis=-1
    )


def mix(center: float, width: float) -> np.ndarray:
    """Discrete normal weights on timing, with an exact one-midpoint limit."""
    if width == 0 and center in T:
        return (center == T).astype(float)
    if not (0 <= center <= 90 and 0 < width <= 50):
        raise ValueError("Invalid mixture")
    logits = -0.5 * ((T - center) / width) ** 2
    v = np.exp(logits - logits.max())
    return v / v.sum()
