"""Paired simulation control with explicit off-family and noise-law violations."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import assessment, bank, storage


def design(scenario: str) -> bank.Design:
    """Unit clock with crossed levels and a change of schedule between panels."""
    if scenario not in storage.settings()["scenarios"]:
        raise ValueError("Unregistered simulation")

    def inputs(start, stop, other_start, other_stop):
        x = np.zeros((8, 2, 17))
        end = 17 if scenario == "never_returns" else stop
        x[:, 0, start:end] = np.tile([-1.0, -0.3, 0.4, 0.9], 2)[:, None]
        x[:, 1, other_start:other_stop] = np.repeat([-0.7, 1.0], 4)[:, None]
        if scenario == "identical":
            x[:, 1] = x[:, 0]
        return x

    sd = {"louder": 2.0, "quieter": 0.5}.get(scenario, 1.0)
    rho = 0.8 if scenario == "correlated_known" else 0.0
    return bank.Design(
        np.linspace(0, 1, 17), 0, inputs(2, 8, 1, 11), inputs(3, 11, 2, 9), sd, 1.0, rho
    )


def oscillator(u: np.ndarray) -> np.ndarray:
    """Exact held-input response of z'' + 3z' + (5 pi)^2 z = (5 pi)^2 u."""
    w = (5 * np.pi) ** 2
    f = expm(np.array([[0, 1, 0], [-w, -3, w], [0, 0, 0]]) / (u.shape[1] - 1))
    state = np.zeros((len(u), 2))
    out = []
    for column in u.T[:-1]:
        state = state @ f[:2, :2].T + column[:, None] * f[None, :2, 2]
        out.append(state[:, 0])
    return np.stack(out, axis=1).ravel()


def noise(innovations: np.ndarray, rho: float) -> np.ndarray:
    """The first post-start error is stationary. The start itself is exact."""
    if rho == 0:
        return innovations.ravel()
    errors = innovations.copy()
    for k in range(1, errors.shape[1]):
        errors[:, k] = rho * errors[:, k - 1] + np.sqrt(1 - rho**2) * innovations[:, k]
    return errors.ravel()


@dataclass(frozen=True)
class Source:
    d: bank.Design
    scenario: str
    matrices: tuple[np.ndarray, ...]
    noise_rho: float

    @classmethod
    def build(cls, scenario):
        d = design(scenario)
        matrices = list(bank.equations(d, "broad"))
        if scenario == "weak":
            for x in matrices[1:]:
                x[:, matrices[0].shape[1] :] *= 0.1
        if scenario == "new_dynamics":
            u, v = d.levels().transpose(1, 0, 2)
            omitted = [oscillator(v), np.sin(np.pi * u[:, 1:]).ravel(), oscillator(u)]
            matrices = [
                np.column_stack([x, *omitted[: i + 1]]) for i, x in enumerate(matrices)
            ]
        rho = 0.8 if scenario.startswith("correlated_") else 0.0
        return cls(d, scenario, tuple(matrices), rho)

    def draw(self, truth: int, rng: np.random.Generator):
        """Return the responses in units of measurement SD, with start removed."""
        x = self.matrices[truth]
        mu = x @ rng.standard_normal(x.shape[1])
        w = rng.standard_normal((len(self.d.a) + len(self.d.b), self.d.steps))
        return np.split(mu + noise(w, self.noise_rho), [self.d.steps * len(self.d.a)])

    def trial_seed(self, trial: int):
        # Repeat exactly the same data and reference streams for the covariance audit.
        return ("correlated" if self.noise_rho else self.scenario, trial)


def block(src: Source, cfg: dict, truth: int, start: int, stop: int) -> dict:
    """Pair all methods on identical observations. No truth enters an assessor."""
    if truth not in (0, 1, 2) or list(bank.MENUS) != cfg["banks"]:
        raise ValueError("Unknown truth or menu")
    tests = {
        k: assessment.Review.prepare(src.d, k, cfg, cfg["synthetic_grid"])
        for k in cfg["banks"]
    }
    rows = []
    for i in range(start, stop):
        uid = src.trial_seed(3 * i + truth)
        a, b = src.draw(truth, storage.stream(cfg, "observation", uid))
        fit = {k: m.bank.issue(a) for k, m in tests.items()}
        row = {}
        for k, m in tests.items():
            row[k] = m.assess(a, b, *fit[k], storage.stream(cfg, "reference", uid))
        rows.append(row)
    return {
        "scenario": src.scenario,
        "truth": bank.CLASSES[truth],
        "start": start,
        "dimensions": list(tests["broad"].geometry.dimensions),
        "rows": rows,
    }


def _work(args):
    folder, name, plan, scenario, truth, start, cfg = args

    def run():
        return block(
            Source.build(scenario), cfg, truth, start, start + cfg["block_per_truth"]
        )

    observed = locks.stage(folder, name, plan, run)
    if (
        observed["scenario"] != scenario
        or observed["truth"] != bank.CLASSES[truth]
        or observed["start"] != start
        or len(observed["rows"]) != cfg["block_per_truth"]
    ):
        raise ValueError("Simulation block not aligned")
    return name, content_hash({"plan": plan, "value": observed})


def jobs(folder, plan, cfg):
    n = cfg["simulations_per_truth"]
    width = cfg["block_per_truth"]
    if n % width or n < width:
        raise ValueError("Incomplete block schedule")
    for start in range(0, n, width):
        for scenario in cfg["scenarios"]:
            for truth, label in enumerate(bank.CLASSES):
                name = f"{scenario}-{label}-{start:04d}"
                yield folder, name, plan, scenario, truth, start, cfg


def run(root: Path, workers: int, *, smoke: bool = False):
    cfg = storage.settings()
    if smoke:
        cfg.update(simulations_per_truth=2, block_per_truth=2)
    with _lock(root):
        plan = storage.bind(root, {"smoke": smoke}, "simulate")
        specimens = list(jobs(root / "blocks", plan, cfg))
        hashes = dict(storage.parallel(_work, specimens, workers))
        if len(hashes) != len(specimens):
            raise ValueError("Missing simulation block")
        done = ids.write(
            root / "manifest.json", {"plan": plan, "blocks": hashes, "smoke": smoke}
        )
        return {
            "manifest": done[ids.DIGEST],
            "systems": len(hashes) * cfg["block_per_truth"],
            "blocks": len(hashes),
        }


def checked(root: Path, digest: str):
    """Yield only outcomes matching the external manifest and the full protocol."""
    manifest = ids.read(root / "manifest.json", digest)
    plan = manifest["plan"]
    ids.read(root / "plan.json", plan)
    roster = list(jobs(root / "blocks", plan, storage.settings()))
    if manifest["smoke"] or set(manifest["blocks"]) != {s[1] for s in roster}:
        raise ValueError("Not a complete study")
    for folder, name, _, scenario, index, start, cfg in roster:
        block = ids.read(folder / (name + ".json"), manifest["blocks"][name])
        v = block["value"]
        if (
            block["plan"] != plan
            or v["scenario"] != scenario
            or v["truth"] != bank.CLASSES[index]
            or v["start"] != start
            or len(v["rows"]) != cfg["block_per_truth"]
        ):
            raise ValueError("Invalid block")
        yield v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
