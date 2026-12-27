"""Write a small invented study that exercises the whole evaluation path.

    python -m scripts.benchmark_expansion.invented_example --output NEW_FOLDER

The two systems are made up: a leaking tank with one output and a heated rod with two.
They share no law, schedule or name with the benchmark, so anybody may use them for
engineering checks. Three claims about their responses exercise the second kind of
score: one withheld claim on a challenge and two stated ones on forecast events.

The registered methods show a complete submission, one with a reported failure, one
whose curve has the right shape but is impossible, one that lacks a mandatory control, a
constant output and an ``oracle`` that copies the truth. The front of the rod has an
invented largest value of 1.65. The model exceeds it in one valid forecast, which is
counted beside its score.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from autoformalism.benchmarks.expansion import release
from autoformalism.benchmarks.expansion.accuracy import Fitting
from autoformalism.benchmarks.expansion.events import differing
from autoformalism.benchmarks.expansion.scoring import (
    Claim,
    Component,
    Trace,
    is_held,
)
from autoformalism.benchmarks.expansion.submission import FORMAT
from autoformalism.fitting.public_fitting import content_sha256
from scripts.benchmark_expansion import study
from scripts.benchmark_expansion.evaluate import receive, score
from scripts.formal_evaluation import requests

TIME = np.arange(41) / 2.0
Events = dict[str, tuple[np.ndarray, tuple[float, ...]]]  # name: command, starts
ROLES = {"test": "forecast", "challenge": "challenge", "control": "control"}
METHODS = (
    "constant",
    "impossible_curve",
    "lost_control",
    "model",
    "model_with_failure",
    "oracle",
)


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


def _window(first: int, last: int, baseline: str = "pre_pulse") -> dict:
    return {"window_knots": (first, last), "baseline": baseline}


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
        "claims": (
            Claim(
                "lower_level",
                "Less inflow lowers the level.",
                "test_low",
                "level",
                (
                    Component("fall", "window_mean", options=_window(24, 30)),
                    Component(
                        "contrast_with_control",
                        "window_mean",
                        options=_window(24, 30, "control"),
                    ),
                ),
                {"kind": "nearest", "source": "c"},
                withheld=False,
            ),
        ),
    },
    "rod": {
        "family": "invented chain",
        "outputs": {"front": "unspecified", "back": "unspecified"},
        "upper_bounds": {"front": 1.65},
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
            "challenge_two_pulses": (
                step(0, 0.8, 6, 12) + step(0, 0.8, 15, 21),
                (0.0, 0.0),
            ),
            "control_rest": (step(0, 0), (0.0, 0.0)),
        },
        "claims": (
            Claim(
                "stored_heat",
                "The second of two equal heat pulses warms the back end more.",
                "challenge_two_pulses",
                "back",
                (Component("second_peak_change", "second_peak_change"),),
                {"kind": "nearest", "source": "b"},
            ),
            Claim(
                "conduction",
                "Heating the front end warms the back end.",
                "test_inside",
                "back",
                (Component("rise", "window_mean", options=_window(18, 25)),),
                {"kind": "nearest", "source": "b"},
                withheld=False,
            ),
        ),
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


def claim_records(system: dict, future: dict, scales: dict) -> list[dict]:
    """The claims with a training run as yardstick, repeated unchanged."""
    out = []
    for claim in system["claims"]:
        event, control = future[claim.event], future[claim.control]
        commands = [
            np.array([r["inputs"][system["command"]]]) for r in (event, control)
        ]
        changed = tuple(differing(*commands))
        reference = Trace(
            TIME,
            *(np.array(r["targets"][claim.output]) for r in (event, control)),
            changed,
            scales[claim.output],
            is_held(commands[0], changed[0][0]),
        )
        nearest = claim.simple_control["source"]
        curves = solve(system["truth"], *system["train"][nearest])
        simple = dict(zip(system["outputs"], curves, strict=True))[claim.output]
        out.append(study.claim_record(claim, claim.output, reference, simple, 1.0))
    return out


def predictions(system: dict, answers: list[dict]) -> dict[str, dict]:
    """What the model, the constant and the oracle forecast, as events under slots."""
    events, out = system["test"], {"model": {}, "constant": {}, "oracle": {}}
    for a in answers:
        command, start = events[a["event"]]
        curves = solve(system["model"], command, start)
        flat = [[v] * len(TIME) for v in start]
        truth = [a["targets"][k] for k in system["outputs"]]
        for method, values in (
            ("model", curves),
            ("constant", flat),
            ("oracle", truth),
        ):
            targets = dict(zip(system["outputs"], values, strict=True))
            out[method][a["slot"]] = {"time": TIME.tolist(), "targets": targets}
    return out


def build(root: Path) -> str:
    """Write a whole study with its submissions; return the digest of its design."""
    design = {}
    for name, system in SYSTEMS.items():
        public = packet(system)
        folder = release.write_learner(root / "packets", public)
        future = [
            {
                k.removeprefix("external_").removeprefix("fixed_"): v
                for k, v in r.items()
            }
            for r in rows(system, system["test"], "truth")
        ]
        batch, answers = requests._split(future, folder.name)
        scales = Fitting.from_rows(public.train["rows"]).scales
        lookup = {r["trajectory_id"]: r for r in future}
        design[folder.name] = study.enter(
            root,
            system=name,
            family=system["family"],
            primary=list(system["outputs"]),
            clean_packet=folder.name,
            roles={e: ROLES[e.split("_")[0]] for e in lookup},
            request={"packet": folder.name, "batch": batch},
            answers={"packet": folder.name, "phase": "test", "answers": answers},
            claims=claim_records(system, lookup, scales),
            upper_bounds=system.get("upper_bounds"),
        )
        methods = predictions(system, answers)
        slots = {a["event"]: a["slot"] for a in answers}
        gap, lost = dict(methods["model"]), dict(methods["model"])
        shifted = json.loads(json.dumps(methods["model"]))
        if name == "rod":
            gap[slots["test_down"]] = {"failed": "the solver stopped at t = 6.5"}
            del lost[slots["control_rest"]]
        else:  # the right shape, moved down by 2.5: impossible start and level
            targets = shifted[slots["test_low"]]["targets"]
            targets["level"] = [v - 2.5 for v in targets["level"]]
        methods |= {
            "model_with_failure": gap,
            "impossible_curve": shifted,
            "lost_control": lost,
        }
        for method, events in methods.items():
            path = root / "submissions" / method / f"{folder.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            document = {
                "format": FORMAT,
                "packet": folder.name,
                "method": method,
                "events": events,
            }
            path.write_text(json.dumps(document))
    return study.register(root, design, METHODS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    root = parser.parse_args().output
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"use a new output folder: {root}")
    digest = build(root)
    receipt = receive(root, digest)
    for row in score(root, root / "results", digest, receipt=receipt):
        print({k: v for k, v in row.items() if v is not None})


if __name__ == "__main__":
    main()
