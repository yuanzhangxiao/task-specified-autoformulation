"""Create data for a discovery tutorial, independent of any benchmark or archive.

This generator is outside the fitting pipeline. One public output has two realizations.
The two additional packets describe possible worlds, never two simultaneous sensors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from autoformalism.benchmarks.audited_release import seal
from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.research.formal_task import Task
from scripts.verification_feedback.portable import store

CLAUSE = "The drive must affect the output through the internal relay."
PROMPT = f"A. Task\n- {CLAUSE}\nB. Observations\nThe drive is piecewise linear.\n"


def simulate(
    drive: np.ndarray, a: float, b: float, dt: float, output_start: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate z'=u-az, y'=z-by on ramps, from a common zero relay start."""
    if (
        drive.ndim != 2
        or drive.shape[1] < 2
        or not drive.shape[0]
        or not np.isfinite(drive).all()
        or not np.isfinite([a, b, dt, output_start]).all()
        or min(a, b, dt) <= 0
    ):
        raise ValueError(
            "Expected finite commands, positive rates and positive time step"
        )
    generator = np.array([[-a, 0, 1, 0], [1, -b, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
    transition = expm(generator * dt)[:2]
    states = np.zeros((2, *drive.shape))
    states[1, :, 0] = output_start
    for i, slope in enumerate(np.diff(drive, axis=1).T / dt):
        states[:, :, i + 1] = transition @ np.vstack(
            (states[:, :, i], drive[:, i], slope)
        )
    return states[0], states[1]


def reading(measured: bool) -> dict:
    """Only the separate measurement views identify a physical participant."""
    return {
        "L2": {
            "quote": CLAUSE,
            "claims": [
                {
                    "source": "u1",
                    "target": "y1",
                    "kind": "route_via",
                    "actor": "y2" if measured else "internal",
                    "role": "required",
                }
            ],
            "remaining": []
            if measured
            else ["The participant must be the physical relay."],
            "explanation": "The relay mediates an effect of the applied drive.",
            "size": "none",
        }
    }


def packet(
    root: Path, time: list, drive: np.ndarray, y: np.ndarray, z: np.ndarray | None
) -> str:
    """Expose channels and schedules. Keep the candidate equations private."""
    targets = {"output": y}
    if z is not None:
        targets["relay"] = z
    task = Task.model_validate(
        {
            "channels": [{"name": n, "role": "targets", "unit": "V"} for n in targets]
            + [
                {
                    "name": "drive",
                    "role": "external_inputs",
                    "unit": "V",
                    "use": "required",
                }
            ],
            "mechanisms": [
                {"kind": "delayed_path", "source": "drive", "target": "output"}
            ],
            "initialization": "common_hidden_preparation",
            "interpolation": "piecewise_linear",
            "target_access": "initial_only",
            "supplied_histories": "inputs_and_auxiliaries",
            "parameters": "shared",
            "observation_error": "unspecified",
        }
    ).model_dump(mode="json")
    law = {
        "protocol": "measured-targets-v1",
        "exact": [
            "starts",
            "time",
            "external_inputs",
            "auxiliaries",
            "fixed_covariates",
        ],
        "post_start_errors": "none",
        "clipping": False,
        "target_sd": dict.fromkeys(targets, 0.0),
    }
    rows = [
        {
            "trajectory_id": f"train_{i:03}",
            "time": time,
            "external_inputs": {"drive": u.tolist()},
            "fixed_covariates": {},
            "auxiliaries": {},
            "targets": {n: v[i].tolist() for n, v in targets.items()},
        }
        for i, u in enumerate(drive)
    ]
    train = {"name": "train", "rows": rows, "fingerprint": content_sha256(rows)}
    key = "packet_" + content_sha256([PROMPT, task, law, train])[:16]
    dest = root / key
    if dest.is_symlink() or any(p.is_symlink() for p in dest.glob("*")):
        raise ValueError("Linked public files")
    store(dest / "proposer_prompt.txt", PROMPT.encode())
    for name, obj in (("task", task), ("observation", law), ("train", train)):
        seal(dest / f"{name}.json", obj)
    return key


def generate(dest: Path) -> dict:
    """Publish one task, two forecast starts and two withheld measurement views."""
    time = np.linspace(0.0, 12.0, 121)
    knots = [
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0.5, 0.5, 0.5, 0.5],
        [0, 0.3, 0.7, 0.1, 0],
    ]
    commands = np.array([np.interp(time, time[::30], v) for v in knots])
    drive = commands[:-1]
    fast, y = simulate(drive, 2, 0.5, time[1])
    slow, twin = simulate(drive, 0.5, 2, time[1])
    if np.max(abs(y - twin)) > 1e-12:
        raise ArithmeticError("Output agreement failed")
    if dest.is_symlink():
        raise ValueError("Linked example directory")
    with _lock(dest):
        packets = {
            name: packet(dest, time.tolist(), drive, y, z)
            for name, z in (("fit", None), ("fast", fast), ("slow", slow))
        }
        request = {
            "packet": packets["fit"],
            "version": 1,
            "sketches": [],
            "limits": [],
            "reading": reading(False),
        }
        schedule = {
            "time": time.tolist(),
            "inputs": {"drive": commands[-1].tolist()},
            "auxiliaries": {},
            "covariates": {},
        }
        batch = {
            "packet": packets["fit"],
            "batch": [
                {"slot": slot, "schedule": schedule | {"initial": {"output": level}}}
                for slot, level in (("new", 0.0), ("reset", 1.0))
            ],
        }
        for name, obj in (
            ("request", request),
            ("measurement", reading(True)),
            ("schedules", batch),
            ("packets", packets),
        ):
            store(dest / f"{name}.json", (json.dumps(obj, indent=2) + "\n").encode())
    return packets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    print(json.dumps(generate(parser.parse_args().dest), indent=2))
