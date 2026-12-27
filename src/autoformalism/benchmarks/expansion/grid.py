"""The planned conditions, read from the frozen run grid.

Qualification loops over these rows instead of over its own list of combinations, so
a planned presentation cannot be forgotten and an unplanned one is not reported as
official. The grid holds no simulator parameter, outcome or seed.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from autoformalism.benchmarks.expansion.candidates import NAMINGS, tier_outputs
from autoformalism.benchmarks.expansion.observe import STRIDES
from autoformalism.benchmarks.expansion.systems import LAWS, SYSTEMS

PROJECT = Path(__file__).resolve().parents[4]  # not the current folder
GRID = PROJECT / "configs/phase_c_expansion_run_grid.csv"
GRID_SHA256 = "81b97d1a77ce30056066ed9ac2807bb81cee43df4bfd090a5f9424f40d0cc43c"
CLEAN, CONDITIONS = 37, 136


@dataclass(frozen=True)
class Condition:
    """One planned training view of one system and law."""

    name: str
    stage: int
    system: str
    law: str
    naming: str
    tier: str
    percent: int
    replicate: int
    stride: int
    primary: bool

    @property
    def clean(self) -> bool:
        """A clean presentation on the full clock."""
        return self.percent == 0 and self.stride == 1

    @property
    def presentation(self) -> str:
        return f"{self.system}_{self.law}_{self.naming}_{self.tier}"


def _condition(row: dict) -> Condition:
    if row["keep_full_forcing"] != "1":
        raise ValueError(f"{row['condition']}: the forcing clock must stay complete")
    item = Condition(
        name=row["condition"],
        stage=int(row["stage"]),
        system=row["system"],
        law=row["law"],
        naming=row["naming"],
        tier=row["tier"],
        percent=int(row["noise_percent_of_clean_training_sd"]),
        replicate=int(row["acquisition_replicate"] or 0),
        stride=int(row["target_stride"]),
        primary=row["primary"] == "1",
    )
    if (
        item.system not in SYSTEMS
        or item.law not in LAWS
        or item.naming not in NAMINGS
        or item.stride not in STRIDES
        or item.presentation != row["clean_presentation"]
        or item.clean != (row["condition"] == row["clean_presentation"])
    ):
        raise ValueError(f"{item.name}: inconsistent grid row")
    tier_outputs(SYSTEMS[item.system], item.tier)
    return item


def load(path: Path = GRID, expected: str = GRID_SHA256) -> list[Condition]:
    """All planned conditions of the frozen grid, checked against its digest."""
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("the run grid differs from the frozen design")
    with path.open(newline="") as stream:
        rows = [_condition(r) for r in csv.DictReader(stream)]
    names = {r.name for r in rows}
    if len(names) != len(rows) or len(rows) != CONDITIONS:
        raise ValueError("unexpected number of conditions")
    if sum(r.clean for r in rows) != CLEAN:
        raise ValueError("unexpected number of clean presentations")
    if {r.presentation for r in rows} - {r.name for r in rows if r.clean}:
        raise ValueError("a condition has no clean presentation on the grid")
    return rows
