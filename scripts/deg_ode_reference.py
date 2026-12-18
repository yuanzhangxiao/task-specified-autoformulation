"""Independent simulated development and challenge data for deterministic ODEs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha
from scripts.deg_simulation import Scenario

ROOT = Path("output/deg-study/ode")
PANELS = {
    "fit": (
        Scenario("limited", mutation=0.00018),
        Scenario("small", capacity=3000),
        Scenario("long", adult_cycle=55, center=45),
        Scenario("abundant", mutation=0.00055, capacity=40000),
        Scenario("gentle", scale=0.006, center=44),
    ),
    "check": (
        Scenario("sparse", mutation=0.00025, center=41),
        Scenario("short", adult_cycle=32, center=55),
        Scenario("smallfixed", capacity=4000, fixed=0.0015),
    ),
    "challenge": (
        Scenario("early", center=35),
        Scenario("late", center=55),
        Scenario("few", mutation=0.00012, center=48),
        Scenario("wide", mutation=0.00012, center=48, capacity=45000),
        Scenario("slowmix", mutation=0.0004, capacity=18000, adult_cycle=58),
        Scenario("positive", fixed=0.00175, capacity=15000),
    ),
}
SIZES = {"fit": 80, "check": 80, "challenge": 120}


def path(split: str, scenario: Scenario) -> Path:
    """One independently resumable file per scenario and split."""
    return ROOT / "reference" / split / f"{scenario.name}.csv"


def generate(task: tuple[str, Scenario]) -> None:
    """Generate a sealed cohort, interruptible at each individual."""
    split, scenario = task
    dest = path(split, scenario)
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = f"ode-{split}-{scenario.name}"
    folder = dest.parent / scenario.name
    folder.mkdir(exist_ok=True)
    sim.panel(folder, name, (scenario,), SIZES[split])
    raw = folder / f"{name}.csv"
    save(
        dest.with_suffix(".json"),
        {
            "sha": sha(raw),
            "scenario": asdict(scenario),
            "port": sha(Path(sim.__file__)),
            "n": SIZES[split],
        },
    )
    raw.replace(dest)


def read(split: str, case: Scenario) -> np.ndarray:
    """Verify the reference before extracting within-pool cumulative fractions."""
    dest = path(split, case)
    manifest = dest.with_suffix(".json")
    if not manifest.is_file() or case not in PANELS[split]:
        raise ValueError("Unsealed reference")
    save(
        manifest,
        {
            "sha": sha(dest),
            "scenario": asdict(case),
            "port": sha(Path(sim.__file__)),
            "n": SIZES[split],
        },
    )
    rows = np.loadtxt(dest, delimiter=",", skiprows=1, usecols=range(3, 8))
    runs = rows.reshape(SIZES[split], 101, 5)
    if (runs[:, :, 0] <= 0).any() or (np.diff(runs, axis=2) > 0).any():
        raise ValueError("Invalid reference")
    return runs[..., 1:] / runs[..., :1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, [(s, m) for s, rows in PANELS.items() for m in rows]))
