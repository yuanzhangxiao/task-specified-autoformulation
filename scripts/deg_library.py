"""Simulate locked D2 trajectories for the same schedules as the weekly reference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scripts import deg_events as events
from scripts import deg_finite as finite
from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha

LOCK = Path("output/deg-study/finite/locked.json")
REPLICATES = 512


def cohort(center: int, scheme: str, n: int) -> np.ndarray:
    """Give every midpoint a separate reproducible stream."""
    case = sim.Scenario("link", center=center)
    return finite.sample(case, scheme, n, 711220 + center)


def run(root: Path, lock: Path, n: int = REPLICATES) -> None:
    """Make a new checkpoint per schedule, without seeing incidence data."""
    import json

    scheme = json.loads(lock.read_text())["winner"]
    if n < 1 or scheme not in finite.SCHEMES:
        raise ValueError("Invalid locked settings")
    target = root / "d2"
    save(
        target / "manifest.json",
        {
            "scheme": scheme,
            "n": n,
            "centers": list(events.CENTERS),
            "code": sha(Path(__file__)),
            "sim": sha(Path(sim.__file__)),
            "finite": sha(Path(finite.__file__)),
            "events": sha(Path(events.__file__)),
            "lock": sha(lock),
            "numpy": np.__version__,
        },
    )
    for center in events.CENTERS:
        path = target / f"t{center}.npz"
        if not path.exists():
            events.archive(path, counts=cohort(center, scheme, n))
        save(path.with_suffix(".json"), {"sha256": sha(path)})
        print(f"D2 midpoint {center} complete", flush=True)


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--root", type=Path, default=events.ROOT)
    command.add_argument("--lock", type=Path, default=LOCK)
    options = command.parse_args()
    run(options.root, options.lock)
