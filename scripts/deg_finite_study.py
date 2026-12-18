"""Select the D2 projection using D's development data and freeze evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from scripts import deg_finite as finite
from scripts import deg_reduction as ode
from scripts import deg_simulation as sim

ROOT = Path("output/deg-study/finite")
FRESH = (
    sim.Scenario("mid40", center=40),
    sim.Scenario("mid60", center=60),
    sim.Scenario("weaker", center=60, scale=0.006, bias=-0.25),
    sim.Scenario("combined", mutation=0.0003, capacity=20000, adult_cycle=50),
)
ASSAY = tuple(replace(x, mutation=0.0) for x in (sim.SHIFT, sim.FIXED, sim.NEUTRAL))
BLOCK = 128
BLOCKS = {"train": 2, "validation": 2, "test": 4, "fresh": 4, "founder": 16}
FRESH_N = 100
SETTINGS = sim.PANELS | {"fresh": FRESH, "founder": ASSAY}
ORIGINAL = {
    "train": "9a6d4dad78c90d018e99e1ec07ca054f204808cf589ae4e24bffe71d8f8db40a",
    "validation": "3aae0e51d7452daadf4b0c4c8511381caf614b49581daef9cc50fd61245268f0",
    "test": "1af43dc9c005565411214b73a2223b7bf9b335ddff83fb7e928c1ed12c845ab4",
}


def digest(path: Path) -> str:
    """Bind the local experiment to its source and data."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def design() -> dict:
    """Independent seeds for every cohort, scheme and batch."""
    return {
        "code": {
            f.name: digest(f)
            for f in map(Path, (__file__, sim.__file__, finite.__file__, ode.__file__))
        },
        "numpy": np.__version__,
        "original": ORIGINAL,
        "block": BLOCK,
        "batches": BLOCKS,
        "schemes": list(finite.SCHEMES),
        "scenarios": {k: [asdict(x) for x in v] for k, v in SETTINGS.items()},
        "new_reference_size": FRESH_N,
    }


def original(split: str) -> np.ndarray:
    """D's archived histories in scenario, replicate, age, threshold order."""
    path = sim.ROOT / f"{split}.csv"
    if digest(path) != ORIGINAL[split]:
        raise ValueError(f"Changed reference for {split}")
    settings = sim.PANELS[split]
    y = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(3, 8), dtype=int)
    y = y.reshape(len(settings), 50, 101, 5)
    return ode.fractions(
        {x.name: v for x, v in zip(settings, y, strict=True)}, settings
    )


def batch(
    root: Path, split: str, scheme: str, model: sim.Scenario, index: int
) -> np.ndarray:
    """Resume a disjoint group of histories, verifying all cached bytes."""
    tag = f"d2:{split}:{scheme}:{model.name}:{index}"
    seed = int(hashlib.sha256(tag.encode()).hexdigest()[:16], 16)
    path = root / "batches" / split / scheme / f"{model.name}-{index}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        result = finite.sample(model, scheme, BLOCK, seed, founder=split == "founder")
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, result, allow_pickle=False)
        tmp.replace(path)
    sim.lock(path.with_suffix(".json"), {"seed": seed, "sha256": digest(path)})
    values = np.load(path, allow_pickle=False)
    if values.shape != (BLOCK, 101, 5) or values.dtype != np.int64:
        raise ValueError("Invalid checkpoint")
    return values


def cohort(root: Path, split: str, scheme: str) -> dict[str, np.ndarray]:
    """Collect the batches for a complete prediction or evaluation."""
    result = {}
    for setting in SETTINGS[split]:
        result[setting.name] = np.concatenate(
            [batch(root, split, scheme, setting, i) for i in range(BLOCKS[split])]
        )
    return result


def compare(target: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """RMSE of across-replicate means and standard deviations on the same grid."""
    error = ode.rmse(target.mean(axis=1) - predicted.mean(axis=1))
    spread = ode.rmse(target.std(axis=1, ddof=1) - predicted.std(axis=1, ddof=1))
    return {"mean_rmse": float(error), "sd_rmse": float(spread)}


def select(root: Path, test: bool = False) -> dict:
    """Development only. Require a matching lock to touch evaluation data."""
    path = root / "locked.json"
    spec = design()
    if path.exists():
        record = json.loads(path.read_text())
        if record["design"] != spec:
            raise ValueError("D2 design changed")
        score = record["scores"]
    else:
        if test:
            raise ValueError("Freeze selection first")
        sim.lock(root / "design.json", spec)
        score = {s: {} for s in finite.SCHEMES}
        for split in ("train", "validation"):
            target = original(split)
            for scheme in finite.SCHEMES:
                data = cohort(root, split, scheme)
                predicted = ode.fractions(data, SETTINGS[split])
                score[scheme][split] = compare(target, predicted)
                print(split, scheme, score[scheme][split], flush=True)
    winner = min(
        finite.SCHEMES,
        key=lambda k: (
            score[k]["validation"]["mean_rmse"],
            score[k]["train"]["mean_rmse"],
        ),
    )
    result = {"winner": winner, "design": spec, "scores": score}
    sim.lock(path, result)
    return result


def evaluate(root: Path, lock: dict, split: str) -> None:
    """Export the fixed model's predictions without modifying the lock."""
    if split not in {"test", "fresh", "founder"} or select(root, test=True) != lock:
        raise ValueError("Unexpected split or projection")
    settings = SETTINGS[split]
    runs = cohort(root, split, lock["winner"])
    target = root / f"{split}.npz"
    if not target.exists():
        temp = target.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **runs)
        temp.replace(target)
    with np.load(target, allow_pickle=False) as data:
        for setting in settings:
            np.testing.assert_array_equal(data[setting.name], runs[setting.name])
    sim.lock(
        target.with_suffix(".json"),
        {"sha256": digest(target), "locked": digest(root / "locked.json")},
    )
    print(target, flush=True)


def reference(root: Path) -> dict[str, np.ndarray]:
    """Generate new simulation references with post-freeze, nonoverlapping seeds."""
    select(root, test=True)
    return sim.panel(root / "reference", "fresh", FRESH, FRESH_N)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument(
        "action", choices=("select", "test", "fresh", "founder", "reference")
    )
    args = cli.parse_args()
    if args.action == "reference":
        reference(args.root)
    elif args.action == "select":
        print(select(args.root)["winner"])
    else:
        evaluate(args.root, select(args.root, test=True), args.action)
