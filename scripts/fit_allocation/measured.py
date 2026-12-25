"""Input adapter for a separate chronological transfer check on DaISy."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import fetch
from scripts.transfer_hybrid.devices import Case
from scripts.transfer_hybrid.records import Request, Sample, Training

from . import panel

SUPPLEMENT = "be0a7c9119af39dc26991bcab136fcd4cb69ec21ea1a5b30aafd2860d6709242"
BASE = "https://ftp.esat.kuleuven.be/pub/SISTA/data/"


@dataclass(frozen=True)
class Record:
    slug: str
    sha: str
    label: str
    rows: int
    dt: float | None
    timestamp: bool
    inputs: tuple[str, ...]
    target: str

    @property
    def text(self) -> str:
        signal = ", ".join(f"x{i + 1} is {v}" for i, v in enumerate(self.inputs))
        scale = "sample ticks" if self.dt is None else "seconds"
        return (
            f"{self.label}. {signal}. Forecast {self.target}. "
            f"Time is in {scale}. Only recorded inputs are supplied in the future."
        )


PANEL = (
    Record(
        "process_industry/exchanger",
        "9ceb12c4d6a18cae00ec2d0aed730de2bf86f9d1b9f4cc2187ca03bf9ffb1117",
        "Heat exchanger",
        4000,
        1.0,
        True,
        ("liquid flow rate",),
        "outlet temperature",
    ),
    Record(
        "mechanical/ballbeam",
        "a98b906802bdad0f4c9dd2f7456a49d2aafdebe2a7e911fdd8ddf5280c057c9e",
        "Ball and beam",
        1000,
        0.1,
        False,
        ("beam angle",),
        "ball position",
    ),
    Record(
        "mechanical/dryer",
        "181d5b90a0bf4c2241b396333a9cec90db85666c26945e9b977bce7a65eda55b",
        "Laboratory dryer",
        1000,
        None,
        False,
        ("heater voltage",),
        "outlet air temperature",
    ),
    Record(
        "mechanical/flutter",
        "ba70e5fa93f2aec6defc32adc937e69e20e02a57fc31d0e5476bd5e0008275a7",
        "Wing flutter",
        1024,
        None,
        False,
        ("the recorded input",),
        "the recorded output",
    ),
    Record(
        "mechanical/robot_arm",
        "ef8c4449d77af4b34652c559e7aa76a92889c5e0218c8a0a0ccafb4602894bb9",
        "Flexible arm",
        1024,
        None,
        False,
        ("reaction torque",),
        "arm acceleration",
    ),
    Record(
        "thermic/thermic_res_wall",
        "cd1413f8eceb3ca3a8fd8290033e695242e689574ce3d6d24d47f9b24e38a1d6",
        "Layered wall",
        1680,
        None,
        False,
        ("interior temperature", "exterior temperature"),
        "heat flow density",
    ),
    Record(
        "thermic/heating_system",
        "6fd53b1d8d73a59721df1bbab99bd8ce5323b7546fc47fedc634c71402d0ca80",
        "Lamp and plate",
        801,
        2.0,
        True,
        ("lamp voltage",),
        "plate temperature",
    ),
)


def split(info: Record, table: np.ndarray) -> Case:
    """Drop timestamp columns. Keep all declared inputs and a common training cut."""
    if table.shape != (info.rows, int(info.timestamp) + len(info.inputs) + 1):
        raise ValueError("Different channel layout")
    if info.timestamp and np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError("Unordered record")
    cut = 3 * info.rows // 4
    x, y = table[None, :, int(info.timestamp) : -1], table[None, :, -1]
    train = Training(
        Sample(x[:, :cut], y[:, :cut]), np.array([0]), info.text, info.dt or 1.0
    )
    return Case(
        train,
        Request(x, cut),
        y[:, cut:],
        {
            "group": "daisy",
            "system": info.label,
            "output": 0,
            "unit": "s" if info.dt else "ticks",
        },
    )


def cases(folder: Path, download=False):
    for spec in PANEL:
        suffix = spec.slug + ".dat.gz"
        path = folder / Path(suffix).name
        fetch.obtain(path, spec.sha, BASE + suffix, download=download)
        yield split(spec, np.loadtxt(path))


def prepare(root: Path, download=False):
    if (
        ids.sha(panel.PLAN.with_name("PHASE_C_FIT_ALLOCATION_TRANSFER.md"))
        != SUPPLEMENT
    ):
        raise ValueError("Transfer specification changed")
    sub = root / "equipment"
    pin = panel.install(
        sub,
        cases(root / "datasource", download),
        len(PANEL),
        {
            "protocol": SUPPLEMENT,
            "adapter": ids.sha(Path(__file__)),
            "catalog": ids.content_hash([asdict(v) for v in PANEL]),
        },
    )
    batch = panel.register(sub, pin, set())
    return ids.write(
        root / "equipment.json",
        {"supplement": SUPPLEMENT, "batches": {"equipment": batch}},
    )[ids.DIGEST]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    print(prepare(args.root, args.download))
