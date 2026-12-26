"""Write a small invented study that exercises the whole evaluation path.

    python -m scripts.benchmark_expansion.invented_example --output NEW_FOLDER

The two systems are made up: a leaking tank with one output and a heated rod with two.
They share no law, schedule or name with the benchmark, so anybody may use them for
engineering checks. The four methods show a complete submission, one with a reported
failure, one whose curve has the right shape but is impossible, and a constant output.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.audited_release import seal
from autoformalism.benchmarks.expansion import release
from autoformalism.benchmarks.expansion.submission import FORMAT
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion.evaluate import score
from scripts.formal_evaluation import requests

TIME = np.arange(41) / 2.0
Events = dict[str, tuple[np.ndarray, tuple[float, ...]]]  # name: command, starts


def solve(rhs: Callable, command: np.ndarray, start: tuple, steps: int = 20) -> list:
    """Classical Runge-Kutta on the piecewise-linear command; one list per output."""
    x, out = np.array(start, float), [np.array(start, float)]
    for i, h in enumerate(np.diff(TIME)):
        d = h / steps

        def drive(f, i=i):
            return command[i] + f * (command[i + 1] - command[i])

        for j in range(steps):
            k1 = rhs(x, drive(j / steps))
            k2 = rhs(x + d / 2 * k1, drive((j + 0.5) / steps))
            k3 = rhs(x + d / 2 * k2, drive((j + 0.5) / steps))
            k4 = rhs(x + d * k3, drive((j + 1) / steps))
            x = x + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x)
    return np.array(out).T.tolist()


def step(low: float, high: float, start: int = 10, stop: int = 41) -> np.ndarray:
    """A command at one level that visits another between two knots."""
    out = np.full(len(TIME), float(low))
    out[start:stop] = high
    return out


def _tank(leak: float) -> Callable:
    return lambda x, u: np.array([u - leak * x[0]])


def _rod(loss: float) -> Callable:
    return lambda x, u: np.array([u - loss * x[0], x[0] - x[1]])


SYSTEMS = {
    "tank": {
        "family": "invented store",
        "outputs": {"level": "positive"},
        "command": "inflow",
        "truth": _tank(0.5),
        "model": _tank(0.55),
        "train": {
            "a": (step(1, 1), (2.0,)),
            "b": (step(1, 2), (2.0,)),
            "c": (step(1, 0.5, 10, 20), (2.0,)),
            "d": (step(1, 1), (3.0,)),
        },
        "test": {
            "test_inside": (step(1, 1.5, 6, 18), (2.5,)),
            "test_low": (step(1, 0.6, 12, 30), (2.0,)),
            "test_new_start": (step(1, 1), (4.0,)),
            "test_new_command": (step(1, 3, 14, 22), (2.0,)),
            "control_rest": (step(1, 1), (2.0,)),
        },
    },
    "rod": {
        "family": "invented chain",
        "outputs": {"front": "unspecified", "back": "unspecified"},
        "command": "heater",
        "truth": _rod(1.0),
        "model": _rod(0.9),
        "train": {
            "a": (step(0, 0), (0.0, 0.0)),
            "b": (step(0, 1), (0.0, 0.0)),
            "c": (step(0, -1, 8, 16), (0.0, 0.0)),
            "d": (step(0, 0), (0.5, 0.0)),
        },
        "test": {
            "test_inside": (step(0, 0.8, 5, 25), (0.0, 0.0)),
            "test_down": (step(0, -0.7, 9, 21), (0.25, 0.0)),
            "test_new_start": (step(0, 0.5, 6, 20), (0.0, -0.4)),
            "test_new_command": (step(0, 1.6, 10, 18), (0.0, 0.0)),
            "control_rest": (step(0, 0), (0.0, 0.0)),
        },
    },
}
NOTICE = "Invented example for engineering checks. It is not a benchmark system.\n"


def rows(system: dict, events: Events, law: str) -> list[dict]:
    """Public training rows of one invented system."""
    out = []
    for name, (command, start) in events.items():
        curves = solve(system[law], command, start)
        out.append(
            {
                "trajectory_id": name,
                "time": TIME.tolist(),
                "targets": dict(zip(system["outputs"], curves, strict=True)),
                "auxiliaries": {},
                "external_inputs": {system["command"]: command.tolist()},
                "fixed_covariates": {},
            }
        )
    return out


def packet(system: dict) -> release.Packet:
    """The four learner files, valid under the frozen task schema."""
    data = rows(system, system["train"], "truth")
    for i, row in enumerate(data, 1):
        row["trajectory_id"] = f"train_{i:02d}"
    outputs = system["outputs"]
    channels = [
        {"name": k, "role": "targets", "unit": "", "domain": d}
        for k, d in outputs.items()
    ]
    channels.append(
        {
            "name": system["command"],
            "role": "external_inputs",
            "unit": "",
            "use": "required",
        }
    )
    task = {
        "channels": channels,
        "initialization": "common_hidden_preparation",
        "mechanisms": [
            {"kind": "path", "source": system["command"], "target": next(iter(outputs))}
        ],
        "interpolation": "piecewise_linear",
        "target_access": "initial_only",
        "supplied_histories": "inputs_and_auxiliaries",
        "parameters": "shared",
        "observation_error": "unspecified",
    }
    observation = {"percent": 0, "post_start_errors": "none"}
    train = {"name": "train", "fingerprint": content_sha256(data), "rows": data}
    return release.Packet(NOTICE, task, observation, train)


def predictions(system: dict, answers: list[dict]) -> dict[str, dict]:
    """The four invented methods, as submitted events under public slots."""
    events, out = system["test"], {"model": {}, "constant": {}}
    for a in answers:
        command, start = events[a["event"]]
        curves = solve(system["model"], command, start)
        flat = [[v] * len(TIME) for v in start]
        for method, values in (("model", curves), ("constant", flat)):
            targets = dict(zip(system["outputs"], values, strict=True))
            out[method][a["slot"]] = {"time": TIME.tolist(), "targets": targets}
    return out


def build(root: Path) -> None:
    """Write packets, requests, answers, the design file and the submissions."""
    design = {}
    for name, system in SYSTEMS.items():
        folder = release.write_learner(root / "packets", packet(system))
        design[folder.name] = {
            "system": name,
            "family": system["family"],
            "primary": list(system["outputs"]),
            "clean_packet": folder.name,
        }
        future = [
            {
                k.removeprefix("external_").removeprefix("fixed_"): v
                for k, v in r.items()
            }
            for r in rows(system, system["test"], "truth")
        ]
        public, answers = requests._split(future, folder.name)
        ask = {"packet": folder.name, "batch": public}
        seal(root / "requests" / f"{folder.name}.json", ask)
        seal(root / "answers" / f"{folder.name}.json", {"answers": answers})
        methods = predictions(system, answers)
        slots = {a["event"]: a["slot"] for a in answers}
        gap = dict(methods["model"])
        shifted = json.loads(json.dumps(methods["model"]))
        if name == "rod":
            gap[slots["test_down"]] = {"failed": "the solver stopped at t = 6.5"}
        else:  # the right shape, moved down by 2.5: impossible start and level
            targets = shifted[slots["test_low"]]["targets"]
            targets["level"] = [v - 2.5 for v in targets["level"]]
        methods |= {"model_with_failure": gap, "impossible_curve": shifted}
        for method, events in methods.items():
            path = root / "submissions" / method / f"{folder.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            document = {"format": FORMAT, "packet": folder.name, "events": events}
            path.write_text(json.dumps(document))
    (root / "design.json").write_text(json.dumps(design, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    root = parser.parse_args().output
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"use a new output folder: {root}")
    build(root)
    for row in score(root, root / "results"):
        print({k: v for k, v in row.items() if v is not None})


if __name__ == "__main__":
    main()
