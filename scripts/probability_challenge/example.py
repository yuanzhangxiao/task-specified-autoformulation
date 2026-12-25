"""Reproducible synthetic circuit example for both CLI modes. No official data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from scripts.constructed_assessment import apply, review
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.ordered_assessment import storage
from scripts.probabilistic_assessment import registered
from scripts.probabilistic_assessment.evidence import implications

SD = 0.03
DELTA = 0.04
SEED = 274278


def signal():
    """The measured voltage stores past input. No hidden state is necessary."""
    time = np.arange(41) / 5

    def panel(amplitudes, windows):
        x = np.zeros((2 * len(amplitudes), 2, len(time)))
        for j, (amplitude, (start, stop)) in enumerate(
            zip(amplitudes, windows, strict=True)
        ):
            x[2 * j + 1, 0, start:stop] = amplitude
            x[2 * j : 2 * j + 2, 1, 1:] = 0.3 * np.cos(j + 1)
        return x.tolist()

    return {
        "statement": "current_only",
        "background": "",
        "assumptions": {
            "inputs": "exact_held",
            "noise": "independent_gaussian",
            "preparation": "common_exact",
            "assessment": "independent_events",
        },
        "prior": {"masses": [1 / 3] * 3, "delta": DELTA, "scale": 0.1},
        "experiment": {
            "time": time.tolist(),
            "sd": SD,
            "query": 0,
            "a": {
                "x": panel(
                    [0.5, -0.4, 1.0, 0.7, -0.8],
                    [(3, 12), (4, 22), (5, 30), (10, 23), (12, 25)],
                )
            },
            "b": {
                "x": panel(
                    [1.0, -0.5, 0.65, -1.0], [(5, 15), (3, 18), (8, 24), (13, 33)]
                )
            },
        },
    }


def solve(x: np.ndarray) -> np.ndarray:
    """Exact RC solution on each hold of length 0.2, with time constant one."""
    drive = x[:, 0] + 0.2 * x[:, 1]
    y = np.zeros_like(drive)
    for i in range(drive.shape[1] - 1):
        y[:, i + 1] = drive[:, i] + (y[:, i] - drive[:, i]) * np.exp(-0.2)
    return y


def _panel(d: dict, panel: str):
    noiseless = solve(np.asarray(d["experiment"][panel]["x"]))
    noisy = noiseless.copy()
    rng = np.random.default_rng([SEED, int(panel == "b")])
    noisy[:, 1:] += rng.normal(0, SD, noisy[:, 1:].shape)
    return noisy


def run(folder: Path):
    """Materialize the three inputs in order. Leave the five readings auditable."""
    root = folder / "run"
    path, train, independent = (folder / x for x in ("design.json", "a.json", "b.json"))
    with _lock(folder):
        locks.pin(folder, {"seed": SEED}, {"source": ids.sha(Path(__file__))})
        design = signal()
        storage.export(path, design)
        q = registered.run("register", path, root)
        a = {"y": _panel(design, "a").tolist()}
        storage.export(train, a)
        first = registered.run("issue", path, root, q["registered"], train)
        storage.export(independent, {"y": _panel(design, "b").tolist()})
        answer = registered.run(
            "assess", path, root, q["registered"], train, first["issued"], independent
        )
        public = {
            **design,
            "experiment": {
                **design["experiment"],
                "a": {**design["experiment"]["a"], **a},
            },
        }
        storage.export(folder / "public.json", public)
        joint = answer["decision"]
        readings = review.hypotheses(joint["depth"], None, None, False, "x0", "y")[
            "questions"
        ]
        odds = implications(joint["class_probabilities"])
        table = {
            k: {
                "action": readings[k]["action"],
                "judgement": readings[k]["judgement"],
                "conditional": odds[k],
            }
            for k in apply.STATEMENTS
        }
        return {
            "registered": q,
            "issued": first,
            "outcome": answer,
            "five_readings": storage.export(folder / "readings.json", table),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
