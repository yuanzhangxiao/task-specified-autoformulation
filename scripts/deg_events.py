"""Record driver opportunities and actual hits without altering the weekly process."""

from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import deg_simulation as sim

ROOT = Path("output/deg-study/bridge")
CENTERS = tuple(range(0, 91, 5))
N = 96


class Recorder:
    """Tap the mutation draw between division and thinning. Consume no extra draws."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.week = 0
        self.call = 0
        self.flows = np.zeros((sim.HORIZON, 2, 4), dtype=np.int64)

    def binomial(self, trials: np.ndarray, p: np.ndarray | float) -> np.ndarray:
        result = self.rng.binomial(trials, p)
        if self.call % 3 == 1:
            if trials.ndim != 1 or not np.isscalar(p):
                raise ValueError("Unexpected mutation call")
            y = self.week // sim.WEEKS
            k = min(len(trials), 4)
            self.flows[y, 0, :k] += trials[:k]
            self.flows[y, 1, :k] += result[:k]
        self.call += 1
        return result


def trace(model: sim.Scenario, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Replay the all-wild-type initialization and count the pre-retention hits."""
    rng = np.random.default_rng(seed)
    pool = rng.multinomial(model.initial, [1 / 3] * 3)[None, :]
    record = Recorder(rng)
    weeks = sim.HORIZON * sim.WEEKS
    history = model.selection(np.arange(weeks + 1) / sim.WEEKS)
    census = np.zeros((sim.HORIZON + 1, 5), dtype=np.int64)
    census[0, 0] = model.initial
    for i, capacity in enumerate(sim.capacity_curve(model, weeks)):
        record.week = i
        pool = sim.week(pool, model, record, int(capacity), history[: i + 2])
        if (i + 1) % sim.WEEKS == 0:
            counts = np.cumsum(pool.sum(axis=1)[::-1])[::-1][:5]
            census[(i + 1) // sim.WEEKS, : len(counts)] = counts
    if record.call != 3 * weeks:
        raise ArithmeticError("Unexpected number of draws")
    return census, record.flows


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(path: Path, **values: np.ndarray) -> None:
    """Commit one complete history or final panel and its checksum."""
    temp = path.with_suffix(f".{os.getpid()}.part")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temp.replace(path)
    sim.lock(path.with_suffix(".json"), {"sha256": digest(path)})


def one(job: tuple[Path, int, int]) -> Path:
    root, center, index = job
    path = root / f"t{center:02}-{index:03}.npz"
    if path.exists():
        sim.lock(path.with_suffix(".json"), {"sha256": digest(path)})
        return path
    tag = f"deg-events-v1-{center}-{index}".encode()
    seed = int.from_bytes(hashlib.sha256(tag).digest()[:8], "big")
    counts, flows = trace(sim.Scenario("shift", center=center), seed)
    archive(path, counts=counts, flows=flows)
    return path


def run(root: Path, workers: int, n: int = N, centers: tuple = CENTERS) -> None:
    """Build a reusable panel independent of every diagnosis series."""
    if n < 1 or workers < 1 or len(set(centers)) != len(centers) or not centers:
        raise ValueError("Invalid panel")
    cache = root / "histories"
    cache.mkdir(parents=True, exist_ok=True)
    sim.lock(
        cache / "design.json",
        {
            "centers": list(centers),
            "n": n,
            "numpy": np.__version__,
            "script": digest(Path(__file__)),
            "reference": digest(Path(sim.__file__)),
        },
    )
    dest = root / "panel.npz"
    if dest.exists():
        sim.lock(dest.with_suffix(".json"), {"sha256": digest(dest)})
        return
    tasks = [(cache, c, i) for c in centers for i in range(n)]
    arrays = {"counts": [], "flows": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, path in enumerate(pool.map(one, tasks, chunksize=2), 1):
            with np.load(path, allow_pickle=False) as obs:
                for name, rows in arrays.items():
                    rows.append(obs[name])
            if j % n == 0:
                print(f"{j}/{len(tasks)} complete", flush=True)
    archive(
        dest,
        centers=np.asarray(centers),
        **{
            k: np.stack(v).reshape(len(centers), n, *v[0].shape)
            for k, v in arrays.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.root, args.workers)
