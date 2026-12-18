"""Post hoc Monte Carlo precision for the frozen Experiment D test cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts import deg_reduction as ode
from scripts import deg_simulation as sim

SCENARIOS = [s.name for s in sim.TEST]
CAP4, POISSON = 19, 3  # Zero-based positions in the frozen model list.
REPEATS, DRAWS, SEED = 50, 10_000, 39950
LEVEL = 0.1
# Bind the row order as well as the counts, seeds, design and trained parameters.
FROZEN = {
    "test.csv": "1af43dc9c005565411214b73a2223b7bf9b335ddff83fb7e928c1ed12c845ab4",
    "locked.json": "623a326126bd794d14839bb144bc1a53933a8c894cfeb4dc7579bb51e6d8d3f5",
    "test.json": "edeb80e380e0b93959ac3d90e0bfb4e2ccee086e233f6dd98a60c8f5d4f98d87",
    "runs/test/manifest.json": (
        "672500493c2daec666e58ac14120859d4923340eb226eeefd3b796389985c761"
    ),
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_panel(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Recover individual fractions and replay the two fixed test predictions."""
    for name, expected in FROZEN.items():
        if _sha(root / name) != expected:
            raise ValueError(f"Changed frozen input: {name}")
    locked = json.loads((root / "locked.json").read_text())
    manifest = json.loads((root / "runs/test/manifest.json").read_text())
    if (
        manifest["port"] != _sha(Path(sim.__file__))
        or locked["design"]["ode_sha256"] != _sha(Path(ode.__file__))
        or locked["winner"] != CAP4
    ):
        raise ValueError("Changed Experiment D sources or selection")
    # sim.panel writes scenario, replicate, age in that order, with total then tails.
    counts = np.loadtxt(
        root / "test.csv", delimiter=",", skiprows=1, usecols=range(3, 8), dtype=int
    ).reshape(len(sim.TEST), REPEATS, sim.HORIZON + 1, 5)
    data = ode.fractions(dict(zip(SCENARIOS, counts, strict=True)), sim.TEST)
    indices = (CAP4, POISSON)
    pred = np.stack([ode.forecast(sim.TEST, locked["models"][i]) for i in indices])
    scores = json.loads((root / "test.json").read_text())["models"]
    expected_rmse = [scores[i]["rmse"] for i in indices]
    if not np.allclose(
        ode.rmse(pred - data.mean(axis=1)), expected_rmse, atol=1e-12, rtol=0
    ):
        raise ValueError("Frozen RMSE replay failed")
    return data, pred


def statistics(means: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    """Compute paired contrasts per draw. Unreached crossings remain missing."""
    shift50, shift70, large = (
        means[:, SCENARIOS.index(s)] for s in ("shift50", "shift70", "large")
    )

    def timing(y: np.ndarray) -> np.ndarray:
        reached = y >= LEVEL
        return np.where(reached.any(axis=1), reached.argmax(axis=1), np.nan)

    cap, poisson = (100 * ode.rmse(model - means) for model in pred)
    shift = timing(shift70[..., 0]) - timing(shift50[..., 0])
    size = timing(large[..., 3]) - timing(shift50[..., 3])
    change = (large[..., 3] - shift50[..., 3]).mean(axis=1)
    return {
        "shift70_minus_shift50_ge1_years": shift,
        "large_minus_shift50_ge4_years": size,
        "large_minus_shift50_ge4_mean_pp": 100 * change,
        "cap4_rmse_pp": cap,
        "poisson_rmse_pp": poisson,
        "poisson_minus_cap4_rmse_pp": poisson - cap,
    }


def bootstrap(data: np.ndarray, pred: np.ndarray, draws: int, seed: int) -> dict:
    """Resample complete histories independently within each test scenario."""
    scenarios, n, ages, tails = data.shape
    if (scenarios, tails) != (len(SCENARIOS), 4) or pred.shape != (
        2,
        scenarios,
        ages,
        4,
    ):
        raise ValueError(
            "Expected two predictions matching each scenario, age and tail"
        )
    if n < 2 or draws < 1 or not np.isfinite(data).all() or not np.isfinite(pred).all():
        raise ValueError("Need finite predictions, multiple histories and draws")
    point = statistics(data.mean(axis=1)[None], pred)
    rng = np.random.default_rng(seed)
    batches = []
    for start in range(0, draws, 250):
        # One multiplicity applies to every age and threshold of each individual.
        size = (min(250, draws - start), scenarios)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size)
        means = np.einsum("bsi,siat->bsat", weights, data) / n
        batches.append(statistics(means, pred))
    result = {}
    for key, value in point.items():
        samples = np.concatenate([batch[key] for batch in batches])
        valid = samples[np.isfinite(samples)]
        interval = None
        if valid.size:
            interval = np.quantile(
                valid, [0.025, 0.975], method="inverted_cdf"
            ).tolist()
        result[key] = {
            "estimate": float(value[0]) if np.isfinite(value[0]) else None,
            "interval95": interval,
        }
        if key.endswith("_years"):
            result[key]["noncrossing_draws"] = int(draws - valid.size)
            result[key]["draws_by_year_difference"] = {
                str(int(t)): int((valid == t).sum()) for t in np.unique(valid)
            }
    return result


def run(root: Path) -> dict:
    """Replay the single seeded analysis and atomically lock its complete result."""
    data, pred = frozen_panel(root)
    record = {
        "post_hoc": True,
        "inputs_sha256": FROZEN,
        "code_sha256": {
            path.name: _sha(path)
            for path in (Path(__file__), Path(ode.__file__), Path(sim.__file__))
        },
        "seed": SEED,
        "draws": DRAWS,
        "histories_per_scenario": data.shape[1],
        "resampling": "whole histories with replacement, independently per scenario",
        "scenarios": SCENARIOS,
        "fixed_indices": {"cap4": CAP4, "poisson": POISSON},
        "level": LEVEL,
        "interval": "95% percentile (inverted CDF), timing given both crossings",
        "results": bootstrap(data, pred, DRAWS, SEED),
    }
    sim.lock(root / "precision.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=sim.ROOT)
    print(json.dumps(run(parser.parse_args().root), indent=2))
