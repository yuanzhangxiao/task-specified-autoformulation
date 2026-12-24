"""Public estimation sets only. File layouts and plant descriptions end here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from scripts.formal_evaluation import identity as ids

from .records import Request, Sample, Training

ARCHIVES = {
    "CED.zip": [
        "4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e",
        "https://uu.diva-portal.org/smash/get/diva2:1165531/FULLTEXT01.zip",
    ],
    "Tanks.zip": [
        "eb0fa05851e8a7136846c2e3b61fbef87def78d0852c86ab91b02ac5db541b51",
        "https://data.4tu.nl/file/d4810b78-6cdd-48fe-8950-9bd601e5f47f/3b697e42-01a4-4979-a370-813a456c36f5",
    ],
    "Mirror.npz": [
        "bdf6004da1342a8746e51580a57b5ddb8ac400ac5caa48368719c33cbb0ef505",
        "https://raw.githubusercontent.com/merijnfloren/fsm-benchmark-data/main/data/combined_data.npz",
    ],
    "ParWH.zip": [
        "9d01efe9264a921f83b326ee72fdd1ba0e87063cb67265b750efb8e04a4b385d",
        "https://data.4tu.nl/file/5edca002-b132-4985-b8b9-2353c6e85292/2aaf0790-9ade-43d5-a718-39062524fc93",
    ],
    "Silverbox.zip": [
        "2398dda503ac4c30f46c7a1ba09d8a8864d001cc71bbeb59f207a054cc592d8c",
        "https://drive.usercontent.google.com/download?id=17iS-6oBUUgrmiAcrZoG9S5sOaljZnDSy&export=download",
    ],
    "EMPS.zip": [
        "f0e575c2aba2cb1e236516eefb17674b7e1e4a28de6bfcdc5b5ad68193ef9f59",
        "https://drive.usercontent.google.com/download?id=1zwoXYa9-3f8NQ0ohzmjpF7UxbNgRTHkS&export=download",
    ],
}


@dataclass(frozen=True)
class Case:
    fitting: Training
    future: Request
    outcome: np.ndarray
    audit: dict

    def __post_init__(self):
        if (
            self.future.x.shape[2] != self.fitting.full.x.shape[2]
            or self.outcome.shape != self.future.x[:, self.future.cut :, 0].shape
            or not np.isfinite(self.outcome).all()
        ):
            raise ValueError("Inconsistent task")
        if self.future.cut and not np.array_equal(
            self.future.x[:, : self.future.cut], self.fitting.full.x
        ):
            raise ValueError("Missing initial command history")


def _read(root: Path, name: str, part: str, *fields):
    """Whitelisted archive member and fields. No extraction or execution."""
    with ZipFile(root / name) as ar, ar.open(part) as data:
        values = loadmat(data, variable_names=list(fields))
        return [np.asarray(values[key], dtype=float) for key in fields]


def _single(task: str, text: str, dt: float, u, y):
    y = np.asarray(y).reshape(1, -1)
    x = np.asarray(u).reshape(1, -1, 1)
    cut = 3 * x.shape[1] // 4
    fit = Training(Sample(x[:, :cut], y[:, :cut]), np.array([0]), text, dt)
    return Case(
        fit,
        Request(x, cut),
        y[:, cut:],
        {"system": task, "group": "physical", "output": 0},
    )


def _multiple(task: str, text: str, dt: float, x, y, groups, fit: int, *, index=0):
    train = np.zeros(len(x), dtype=bool)
    for g in np.unique(groups):
        train[np.flatnonzero(groups == g)[:fit]] = True
    data = Training(Sample(x[train], y[train]), groups[train], text, dt)
    return Case(
        data,
        Request(x[~train], 0),
        y[~train],
        {"system": task, "group": "physical", "output": index},
    )


def _mirror(root: Path):
    """Use one period of each train realization. Hold out whole realizations."""

    def rows(ar, source):
        return np.concatenate(
            [
                ar[f"{source}_{v}mV_train"][:1024, :, :, 0].transpose(2, 0, 1)
                for v in (100, 200, 300)
            ]
        ).astype(float)

    with np.load(root / "Mirror.npz", allow_pickle=False) as ar:
        x, y = rows(ar, "u"), rows(ar, "y")
    for i in range(3):
        yield _multiple(
            "Steering mirror",
            "A steering mirror is driven by three piezoelectric actuators. "
            "The commands are applied voltages. Predict displacement "
            f"at measurement location {i + 1}. Other displacements are unavailable.",
            1 / 6400,
            x,
            y[:, :, i],
            np.repeat(np.arange(3), 6),
            4,
            index=i,
        )


def physical(root: Path):
    """Convert the registered training portions, in loader order within groups."""
    if any(ids.sha(root / f) != v[0] for f, v in ARCHIVES.items()):
        raise ValueError("Unregistered public data")
    u, y, t = _read(
        root, "Tanks.zip", "CascadedTanksFiles/dataBenchmark.mat", "uEst", "yEst", "Ts"
    )
    yield _single(
        "Cascaded tanks",
        "A pump fills an upper tank that drains into a lower one. "
        "Predict the lower level from the pump command. Overflow is possible.",
        float(t.item()),
        u,
        y,
    )
    a, b, c, d = _read(root, "CED.zip", "DATAUNIF.MAT", "u11", "u12", "z11", "z12")
    yield _multiple(
        "Coupled drives",
        "A motor drive moves a pulley via a flexible belt. "
        "The measured speed loses the direction of rotation. Predict this signal "
        "from a signed drive command.",
        0.02,
        np.stack([a[:400], b[:400]]),
        np.stack([c[:400, 0], d[:400, 0]]),
        np.zeros(2, dtype=int),
        1,
    )
    u, y, t = _read(root, "EMPS.zip", "DATA_EMPS.mat", "vir", "qm", "t")
    yield _single(
        "Positioner",
        "A controlled electromechanical stage experiences friction. "
        "Predict its measured position given the recorded motor force.",
        float(np.diff(t.ravel()[:2]).item()),
        u,
        y,
    )
    a, b = _read(root, "Silverbox.zip", "SilverboxFiles/SNLS80mV.mat", "V1", "V2")
    starts = (40986, 49678, 58370, 67062, 75754, 84446, 93138)

    def periods(z):
        return np.stack([z[0, k : k + 1024] for k in starts])

    yield _multiple(
        "Silverbox",
        "An electronic analog of a mechanical oscillator is "
        "driven by voltage. Predict the displacement-like voltage at its output.",
        1 / 610.35,
        periods(a)[:, :, None],
        periods(b),
        np.zeros(7, dtype=int),
        5,
    )
    u, y, fs = _read(
        root, "ParWH.zip", "ParWHFiles/ParWHData.mat", "uEst", "yEst", "fs"
    )

    def traces(z):
        return z[:1024, 0, :, :].transpose(2, 1, 0).reshape(100, 1024)

    yield _multiple(
        "Parallel circuit",
        "An electrical device contains parallel dynamic "
        "branches and nonlinear components. Predict the measured output voltage from "
        "its applied voltage.",
        1 / float(fs.item()),
        traces(u)[:, :, None],
        traces(y),
        np.repeat(np.arange(5), 20),
        15,
    )
    yield from _mirror(root)
